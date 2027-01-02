# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for TieringOffloadingManager and ExampleSecondaryTierManager.

These tests verify:
1. Basic tiered offloading operations (store, load, lookup)
2. Cascade behavior (chunks stored to all secondary tiers)
3. Promotion behavior (chunks loaded from secondary to primary to GPU)
4. ref_cnt management (chunks protected during async transfers)
5. Eviction coordination between tiers
"""

import mmap
import os
import threading
import time
import uuid
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import contextmanager
from functools import partial
from typing import cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from tests.v1.kv_offload.conftest import (
    TEST_HASH_ALGO,
    flatten_stats,
    make_offloading_config,
    positions_for,
)
from tests.v1.kv_offload.tiering.test_obj_tier import MockNixlAgent, _make_tier
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.state import (
    _parse_tier_filter,
)
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import (
    CompletedTransfer,
    Locality,
    LookupResult,
    Medium,
    OffloadingCounterMetadata,
    OffloadingEvent,
    OffloadingGaugeMetadata,
    OffloadingKVEventsConfig,
    OffloadKey,
    OffloadPolicy,
    ReqContext,
    ScheduleEndContext,
    StepEndContext,
    StoreTrigger,
    TierFilter,
    TierMatcher,
    make_offload_key,
)
from vllm.v1.kv_offload.config import (
    OffloadAccessMode,
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from vllm.v1.kv_offload.cpu import shared_offload_region as region_module
from vllm.v1.kv_offload.cpu.common import (
    CPULoadStoreSpec,
    CPUOffloadingInfo,
    CPUOffloadingMetrics,
)
from vllm.v1.kv_offload.stats import OffloadingStats
from vllm.v1.kv_offload.tiering import spec as tiering_spec_module
from vllm.v1.kv_offload.tiering.backpressure import EMABackpressureDetector
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    ParentContext,
    SecondaryTierManager,
    SecondaryTierRequestContext,
    TieringOffloadingMetrics,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.example.manager import ExampleSecondaryTierManager
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    JobKind,
    TieringOffloadingManager,
    TieringTransferJob,
)
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec
from vllm.v1.metrics.cache_hit_source import CacheHitSource

_CTX = ReqContext(req_id="test")
_MOCK_OFFLOADING_SPEC = MagicMock()


def _parent_ctx(view, lock=None):
    return ParentContext(lock or threading.Lock(), view)


def _mock_mmap_region(num_chunks: int, row_bytes: int = 16):
    """Create a mock SharedOffloadRegion for testing."""
    mock = MagicMock()
    view = memoryview(torch.zeros((num_chunks, row_bytes), dtype=torch.int8).numpy())
    mock.create_kv_memoryview.return_value = view
    return mock


@pytest.fixture
def deferred_tiering_manager(tmp_path, manager_lock):
    page = region_module.mmap.PAGESIZE
    spec = TieringOffloadingSpec(make_offloading_config())
    region = region_module.SharedOffloadRegion(
        engine_id="deferred-tiering-test",
        num_chunks=2,
        rank=None,
        kv_bytes_per_chunk=page,
        cpu_page_size=page,
        populate=False,
        mmap_path=str(tmp_path / "primary.mmap"),
        # Caller-owned path: success does not unlink it.
        unlink_owner=False,
    )
    primary = CPUPrimaryTierOffloadingManager(num_chunks=2, mmap_region=region)
    managers = []

    spec.async_init = True

    def create(*tiers):
        manager = TieringOffloadingManager(
            lock=manager_lock, primary_tier=primary, secondary_tiers=list(tiers)
        )
        managers.append(manager)
        return manager

    try:
        yield create, primary, spec, region
    finally:
        if managers:
            for manager in managers:
                manager.shutdown()
        else:
            primary.shutdown()


def test_request_only_uses_tiers_ready_at_admission(
    deferred_tiering_manager,
    manager_lock,
    monkeypatch,
):
    """CPU stores continue during setup; a late tier only receives new requests."""
    create, primary, spec, _ = deferred_tiering_manager
    started = threading.Event()
    release = threading.Event()
    register = MockNixlAgent._register_memory

    def register_after_release(agent, *args, **kwargs):
        started.set()
        assert release.wait(5)
        return register(agent, *args, **kwargs)

    monkeypatch.setattr(MockNixlAgent, "_register_memory", register_after_release)
    tier, agent = _make_tier(
        offloading_spec=spec,
        primary_kv_view=primary.get_kv_memoryview(),
        lock=manager_lock,
    )
    ready = ExampleSecondaryTierManager(
        spec,
        _parent_ctx(primary.get_kv_memoryview(), manager_lock),
        "ready",
        access_mode="write",
    )
    manager = create(tier, ready)
    old = ReqContext(req_id="before-ready")
    new = ReqContext(req_id="after-ready")
    old_keys, new_keys = to_keys([100]), to_keys([200])
    try:
        assert not started.is_set()
        with manager.lock:
            manager.on_new_request(old)
            manager.on_workers_ready()
            manager.on_workers_ready()
        assert started.wait(5)
        with manager.lock:
            output = manager.prepare_store(
                old_keys, [16], old, trigger=StoreTrigger.ON_COMPUTE
            )
            assert output is not None and tuple(output.keys_to_store) == tuple(old_keys)
            assert not tier.is_ready()
        release.set()
        tier._finish_background_init()
        assert tier.is_ready()
        with manager.lock:
            manager.complete_store(old_keys, [16], old, trigger=StoreTrigger.ON_COMPUTE)
            assert tier.lookup([old_keys[0]], old)[0] is LookupResult.MISS
            assert ready.lookup([old_keys[0]], old)[0] is LookupResult.HIT
            assert not agent._pending and not agent._stored_obj_keys
            manager.on_new_request(new)
            assert tier.lookup([new_keys[0]], new)[0] is LookupResult.RETRY
            output = manager.prepare_store(
                new_keys, [16], new, trigger=StoreTrigger.ON_COMPUTE
            )
            assert output is not None and tuple(output.keys_to_store) == tuple(new_keys)
            manager.complete_store(new_keys, [16], new, trigger=StoreTrigger.ON_COMPUTE)
            for _ in range(2):
                manager.on_schedule_end(
                    ScheduleEndContext(
                        new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
                    )
                )
            assert tier.lookup([new_keys[0]], new)[0] is LookupResult.HIT
            evicting_keys = to_keys([300, 400])
            output = manager.prepare_store(
                evicting_keys, [16, 32], new, trigger=StoreTrigger.ON_COMPUTE
            )
            assert output is not None
            assert tuple(output.keys_to_store) == tuple(evicting_keys)
            manager.complete_store(
                evicting_keys, [16, 32], new, trigger=StoreTrigger.ON_COMPUTE
            )
            manager.on_schedule_end(
                ScheduleEndContext(
                    new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
                )
            )
            assert manager.lookup([new_keys[0]], old)[0] is LookupResult.MISS
            assert manager.lookup([new_keys[0]], new)[0] is LookupResult.HIT_PENDING
            assert manager.commit_hits(new_keys[:1], [16], new) is not None
            for _ in range(2):
                manager.on_schedule_end(
                    ScheduleEndContext(
                        new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
                    )
                )
            assert manager.lookup([new_keys[0]], new)[0] is LookupResult.HIT
            manager.on_request_finished(old)
            manager.on_request_finished(new)
    finally:
        release.set()


def test_failed_deferred_tier_setup_preserves_cpu_stores(
    deferred_tiering_manager, manager_lock, monkeypatch
):
    create, primary, spec, _ = deferred_tiering_manager

    def fail_registration(*args, **kwargs):
        raise RuntimeError("secondary setup failed")

    monkeypatch.setattr(MockNixlAgent, "_register_memory", fail_registration)
    tier, _ = _make_tier(
        offloading_spec=spec,
        primary_kv_view=primary.get_kv_memoryview(),
        lock=manager_lock,
    )
    manager = create(tier)
    with manager.lock:
        manager.on_workers_ready()
    tier._finish_background_init()
    keys = to_keys([100])
    with manager.lock:
        manager.on_new_request(_CTX)
        output = manager.prepare_store(
            keys, [16], _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert output is not None and tuple(output.keys_to_store) == tuple(keys)
        manager.complete_store(keys, [16], _CTX, trigger=StoreTrigger.ON_COMPUTE)
        assert manager.lookup([keys[0]], _CTX)[0] is LookupResult.HIT
        assert not tier.is_ready()
        manager.on_request_finished(_CTX)


@pytest.mark.parametrize("ready_before_reset", [False, True])
def test_deferred_tier_promotion_waits_for_reset_flush(
    deferred_tiering_manager, manager_lock, ready_before_reset
):
    """A late tier cannot overwrite primary slots while old worker DMA drains."""
    create, primary, spec, _ = deferred_tiering_manager
    tier, _ = _make_tier(
        offloading_spec=spec,
        primary_kv_view=primary.get_kv_memoryview(),
        lock=manager_lock,
    )
    keys = to_keys([100, 101])
    manager = create(tier)
    with manager.lock:
        manager.on_new_request(_CTX)
        output = manager.prepare_store(
            keys, positions_for(keys), _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert output is not None and list(output.keys_to_store) == keys
        manager.on_request_finished(_CTX)
        if not ready_before_reset:
            manager.reset_cache(keys)
        manager.on_workers_ready()
    tier._finish_background_init()
    with manager.lock:
        seed = ReqContext(req_id="seed-object")
        assert tier.lookup([keys[0]], seed)[0] is LookupResult.RETRY
        tier.submit_store(
            TieringTransferJob(
                0,
                seed,
                keys[:1],
                kind=JobKind.STORE,
                chunk_ids=np.array([0], dtype=np.int32),
            )
        )
        assert list(tier.get_finished_jobs())[0].success
        if ready_before_reset:
            manager.reset_cache(keys)
        assert _CTX.req_id not in manager._req_state
        new = ReqContext(req_id="after-reset")
        manager.on_new_request(new)
        assert primary.lookup([keys[0]], new)[0] is LookupResult.MISS
        # All primary chunks are held for the flushed stores, so promotion
        # cannot claim a slot until on_reset_flushed().
        assert manager.commit_hits(keys[:1], positions_for(keys[:1]), new) is None
        manager.on_reset_flushed()
        assert manager.lookup([keys[0]], new)[0] is LookupResult.HIT_PENDING
        assert manager.commit_hits(keys[:1], positions_for(keys[:1]), new) is not None
        for _ in range(2):
            manager.on_schedule_end(
                ScheduleEndContext(
                    new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
                )
            )
        assert manager.lookup([keys[0]], new)[0] is LookupResult.HIT
        manager.on_request_finished(new)
        tier.on_request_finished(seed)


def test_shutdown_before_workers_ready_cancels_registration(
    deferred_tiering_manager, manager_lock, monkeypatch
):
    create, primary, spec, region = deferred_tiering_manager
    started = threading.Event()
    monkeypatch.setattr(MockNixlAgent, "_register_memory", lambda *args: started.set())
    tier, _ = _make_tier(
        offloading_spec=spec,
        primary_kv_view=primary.get_kv_memoryview(),
        lock=manager_lock,
    )
    manager = create(tier)
    manager.shutdown()
    manager.on_workers_ready()
    assert not started.is_set()
    assert region.mmap_obj is None


def test_shutdown_preserves_primary_until_registration_finishes(
    deferred_tiering_manager, manager_lock, monkeypatch
):
    create, primary, spec, region = deferred_tiering_manager
    started = threading.Event()
    release = threading.Event()
    register = MockNixlAgent._register_memory

    def register_after_release(agent, *args, **kwargs):
        started.set()
        assert release.wait(10)
        return register(agent, *args, **kwargs)

    monkeypatch.setattr(MockNixlAgent, "_register_memory", register_after_release)
    tier, _ = _make_tier(
        offloading_spec=spec,
        primary_kv_view=primary.get_kv_memoryview(),
        lock=manager_lock,
    )
    manager = create(tier)
    with manager.lock:
        manager.on_workers_ready()
    try:
        assert started.wait(5)
        with monkeypatch.context() as patch:
            patch.setattr(
                "vllm.v1.kv_offload.tiering.deferred_setup._REGISTRATION_JOIN_TIMEOUT_S",
                0,
            )
            for _ in range(2):
                manager.shutdown()
                assert region.mmap_obj is not None
    finally:
        release.set()
    manager.shutdown()
    assert region.mmap_obj is None


def to_keys(int_ids: Iterable[int]) -> list[OffloadKey]:
    return [make_offload_key(str(i).encode(), 0) for i in int_ids]


def count_hits(manager, keys: list[OffloadKey]) -> int | None:
    """Count consecutive lookup hits from the start of keys.

    Returns the count of leading HIT results, or None if any lookup
    returns HIT_PENDING or RETRY.
    """
    count = 0
    for key in keys:
        result = manager.lookup([key], _CTX)[0]
        if result in (LookupResult.HIT_PENDING, LookupResult.RETRY):
            return None
        if result is not LookupResult.HIT:
            break
        count += 1
    return count


def histogram_count_key(metric_name: str, labelvalues: tuple[str, ...]) -> str:
    return f"{metric_name}:{labelvalues}_count"


def has_histogram_count(reduced: dict[str, int | float], metric_name: str) -> bool:
    return any(
        key.startswith(f"{metric_name}:") and key.endswith("_count") for key in reduced
    )


class MetricsSecondaryTierManager(SecondaryTierManager):
    """Test-only secondary tier that declares and emits one labeled metric,
    and publishes one config fact."""

    MY_TIER_METRIC = "my_tier_metric"

    @classmethod
    def build_metric_definitions(cls, extra_config):
        return {
            cls.MY_TIER_METRIC: OffloadingCounterMetadata(
                documentation="Number of bytes served by the test tier.",
                labelnames=("operation",),
            ),
            "active_jobs": OffloadingGaugeMetadata(documentation="Active jobs."),
        }

    @classmethod
    def config_info_keys(cls, extra_config):
        return ("path",)

    def config_info(self):
        return {"path": f"/mnt/{self.tier_type}"}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stats: OffloadingStats | None = None
        self.lookup_result = LookupResult.MISS
        self.finished_jobs: list[JobResult] = []
        self.submitted_loads: list[TransferJob] = []
        self.submitted_stores: list[TransferJob] = []

    def lookup(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
    ) -> Sequence[LookupResult]:
        return [self.lookup_result] * len(keys)

    def submit_store(self, job_metadata: TransferJob) -> None:
        self.submitted_stores.append(job_metadata)
        return

    def submit_load(self, job_metadata: TransferJob) -> None:
        self.submitted_loads.append(job_metadata)
        return

    def get_finished_jobs(self) -> Iterable[JobResult]:
        results = self.finished_jobs
        self.finished_jobs = []
        return results

    def drain_jobs(self) -> None:
        return

    def on_new_request(self, req_context: ReqContext) -> SecondaryTierRequestContext:
        return SecondaryTierRequestContext()

    def get_stats(self) -> OffloadingStats | None:
        stats = self.stats
        self.stats = None
        return stats


@pytest.fixture
def recording_tiers(manager_lock, request):
    class RecordingPrimary(CPUPrimaryTierOffloadingManager):
        def __init__(self):
            super().__init__(num_chunks=getattr(request, "param", 3), mmap_region=None)
            self.batches: list[list[OffloadKey]] = []
            self.eviction_checks: list[OffloadKey] = []

        def is_evictable(self, key):
            self.eviction_checks.append(key)
            return super().is_evictable(key)

        def lookup(self, keys, req_context, **kwargs):
            self.batches.append(list(keys))
            return super().lookup(keys, req_context, **kwargs)

    class RecordingTier(MetricsSecondaryTierManager):
        def __init__(self, name):
            super().__init__(spec, parent_ctx, name)
            self.batches: list[list[OffloadKey]] = []
            self.answers: dict[OffloadKey, LookupResult] = {}

        def lookup(self, keys, req_context):
            self.batches.append(list(keys))
            return [self.answers.get(key, LookupResult.MISS) for key in keys]

    class DiskTier(RecordingTier):
        medium = Medium.STORAGE

    primary = RecordingPrimary()
    spec = TieringOffloadingSpec(make_offloading_config())
    parent_ctx = _parent_ctx(primary.get_kv_memoryview(), manager_lock)
    first, second, peer = (
        RecordingTier("first"),
        DiskTier("second"),
        RecordingTier("peer"),
    )
    manager = TieringOffloadingManager(manager_lock, primary, [first, second, peer])
    try:
        yield manager, primary, first, second, peer
    finally:
        manager.shutdown()


@pytest.mark.parametrize("answer", [LookupResult.MISS, LookupResult.RETRY])
def test_commit_stops_at_unavailable_first_key(recording_tiers, answer):
    manager, primary, first, second, peer = recording_tiers
    keys = to_keys([1, 2])
    a, b = keys
    first.answers = {a: answer, b: LookupResult.HIT}
    manager.on_new_request(_CTX)

    assert manager.commit_hits(keys, positions_for(keys), _CTX) is None
    assert primary.batches == [keys]
    assert first.batches == second.batches == peer.batches == [[a]]


def test_commit_continues_past_inflight_first_key(recording_tiers):
    manager, primary, first, _, _ = recording_tiers
    a, b = to_keys([1, 2])
    manager.on_new_request(_CTX)
    first.answers[a] = LookupResult.HIT
    assert manager.commit_hits([a], [16], _CTX) is not None
    primary.batches.clear()
    first.batches.clear()

    assert manager.commit_hits([a, b], [16, 32], _CTX) is None
    assert primary.batches == [[a, b]]
    assert first.batches == [[b]]


@pytest.mark.parametrize("second", ["resident", "missing", "on_disk"])
def test_recommit_batches_unpinned_resident_first_key(recording_tiers, second):
    manager, primary, _, disk, _ = recording_tiers
    keys = to_keys(range(3))
    a, b, c = keys
    manager.on_new_request(_CTX)
    # Make the second key the oldest so the first stays resident on eviction.
    assert primary.prepare_write([b, a, c], {}, _CTX)
    primary.complete_write([b, a, c], {}, _CTX)
    assert manager.commit_hits(keys, positions_for(keys), _CTX) is not None
    manager.on_schedule_end(ScheduleEndContext((), (), ()))
    assert primary.is_evictable(a) is True
    if second != "resident":
        extra = to_keys([3])
        write = primary.prepare_write(extra, {}, _CTX)
        assert write is not None and write.evicted_keys == [b]
        primary.complete_write(extra, {}, _CTX)
        if second == "on_disk":
            disk.answers[b] = LookupResult.HIT
    primary.batches.clear()

    plan = manager.commit_hits(keys, positions_for(keys), _CTX)

    assert primary.batches == [keys]
    if second == "resident":
        assert plan is not None and plan.readable
        assert not disk.batches
    elif second == "missing":
        assert plan is None
        assert disk.batches == [[b]]
    else:
        assert plan is not None and not plan.readable
        assert plan.sources[b] == CacheHitSource.DISK
        assert disk.batches == [[b]]


def test_commit_uses_first_secondary_hit_for_each_key(recording_tiers):
    manager, primary, first, second, peer = recording_tiers
    a, b, c = to_keys([1, 2, 3])
    first.answers = {a: LookupResult.RETRY, b: LookupResult.HIT}
    second.answers = dict.fromkeys([a, b, c], LookupResult.HIT)
    manager.on_new_request(_CTX)

    plan = manager.commit_hits([a, b, a, c], [16, 32, 48, 64], _CTX)

    assert plan is not None and not plan.readable
    assert plan.sources == {
        a: CacheHitSource.DISK,
        b: first.cache_hit_source,
        c: CacheHitSource.DISK,
    }
    assert primary.batches == [[a, b, c]]
    assert first.batches == [[a], [b], [c]]
    assert second.batches == [[a], [c]]
    assert not peer.batches


@pytest.mark.parametrize("recording_tiers", [10], indirect=True)
@pytest.mark.parametrize("answer", [LookupResult.MISS, LookupResult.RETRY])
@pytest.mark.parametrize("missing", [1, 2])
def test_commit_stops_at_first_unavailable_key(recording_tiers, answer, missing):
    manager, primary, first, second, peer = recording_tiers
    keys = to_keys(range(10))
    manager.on_new_request(_CTX)
    resident = keys[::2]
    assert primary.prepare_write(resident, {}, _CTX)
    primary.complete_write(resident, {}, _CTX)
    misses = keys[1::2]
    first.answers = dict.fromkeys(misses, LookupResult.HIT)
    first.answers[misses[missing]] = answer

    assert manager.commit_hits(keys, positions_for(keys), _CTX) is None
    assert primary.batches == [keys]
    assert first.batches == [[key] for key in misses[: missing + 1]]
    assert second.batches == peer.batches == [[misses[missing]]]

    # A refused commit must not leave earlier hits queued for promotion.
    first.answers.clear()
    assert manager.lookup(misses[:missing], _CTX) == [LookupResult.MISS] * missing


@pytest.mark.parametrize("recording_tiers", [130], indirect=True)
def test_commit_probes_primary_once_for_secondary_hits(recording_tiers):
    manager, primary, first, _, _ = recording_tiers
    keys = to_keys(range(130))
    manager.on_new_request(_CTX)
    first.answers = dict.fromkeys(keys, LookupResult.HIT)

    plan = manager.commit_hits(keys, positions_for(keys), _CTX)

    assert plan is not None and not plan.readable
    assert list(plan.sources) == keys
    assert primary.batches == [keys]
    assert first.batches == [[key] for key in keys]


def test_commit_batches_residents_once(recording_tiers):
    manager, primary, first, _, _ = recording_tiers
    keys = to_keys([1, 2])
    manager.on_new_request(_CTX)
    assert primary.prepare_write(keys, {}, _CTX) is not None
    primary.complete_write(keys, {}, _CTX, success=True)

    plan = manager.commit_hits(keys, positions_for(keys), _CTX)

    assert plan is not None and plan.readable
    assert primary.batches == [keys]
    assert not first.batches


def test_claim_batches_in_key_order_and_excludes_peer(recording_tiers):
    """With one free slot the first key wins even when found on a later tier."""
    manager, primary, first, second, peer = recording_tiers
    resident, writing, a, b, retry, missing = to_keys(range(6))
    first.answers = {b: LookupResult.HIT, retry: LookupResult.RETRY}
    second.answers = {a: LookupResult.HIT}
    parent = manager._tier_parents[peer]
    parent.on_new_request(_CTX)
    assert primary.prepare_write([resident], {}, _CTX) is not None
    primary.complete_write([resident], {}, _CTX, success=True)
    assert primary.prepare_write([writing], {}, _CTX) is not None

    claim = parent.claim_hits([resident, a, b, retry, missing, writing, a], _CTX)

    assert claim.job is not None and list(claim.job.keys) == [resident]
    assert claim.pending_keys == [retry, writing, a]
    assert claim.rejected_keys == [b]
    assert claim.missing_keys == [missing]
    assert primary.batches == [[resident, a, b, retry, missing, writing]]
    assert first.batches == [[a, b, retry, missing]]
    assert second.batches == [[a, retry, missing]]
    assert not peer.batches


def test_claim_with_promote_false_reports_missing(recording_tiers):
    manager, primary, first, second, peer = recording_tiers
    keys = to_keys([1, 2])
    first.answers = dict.fromkeys(keys, LookupResult.HIT)
    parent = manager._tier_parents[peer]
    parent.on_new_request(_CTX)

    claim = parent.claim_hits(keys, _CTX, promote=False)

    assert claim.job is None and claim.missing_keys == keys
    assert primary.batches == [keys]
    assert not first.batches and not second.batches and not peer.batches


def test_unscheduled_plan_stops_at_first_pending_key(recording_tiers):
    manager, primary, first, _, _ = recording_tiers
    resident, a, b = to_keys(range(3))
    writer = ReqContext(req_id="writer")
    manager.on_new_request(_CTX)
    manager.on_new_request(writer)
    assert primary.prepare_write([resident], {}, _CTX)
    primary.complete_write([resident], {}, _CTX, success=True)
    assert manager.prepare_store(
        [a, b], [16, 32], writer, trigger=StoreTrigger.ON_COMPUTE
    )
    plan = manager.commit_hits([resident, a, b], [16, 32, 48], _CTX)
    assert plan is not None and not plan.readable
    primary.batches.clear()

    manager.on_schedule_end(ScheduleEndContext((), (), ()))

    assert primary.batches == [[a]]
    assert primary.is_evictable(resident) is False
    assert not first.batches


@pytest.mark.parametrize("recording_tiers", [4], indirect=True)
def test_unscheduled_plan_batches_remaining_unpinned_keys(recording_tiers):
    manager, primary, first, _, _ = recording_tiers
    resident, *writing = to_keys(range(4))
    manager.on_new_request(_CTX)
    assert primary.prepare_write([resident], {}, _CTX)
    primary.complete_write([resident], {}, _CTX)
    assert primary.prepare_write(writing, {}, _CTX)
    keys = [resident, *writing]
    plan = manager.commit_hits(keys, positions_for(keys), _CTX)
    assert plan is not None and not plan.readable
    primary.complete_write(writing, {}, _CTX)
    primary.batches.clear()

    manager.on_schedule_end(ScheduleEndContext((), (), ()))

    assert primary.batches == [writing[:1], writing[1:]]
    assert primary.is_evictable(resident) is True
    assert not first.batches


@pytest.mark.parametrize("on_disk", [False, True])
def test_recommit_stops_only_if_first_key_is_missing(recording_tiers, on_disk):
    manager, primary, first, disk, _ = recording_tiers
    keys = to_keys(range(3))
    manager.on_new_request(_CTX)
    assert primary.prepare_write(keys, {}, _CTX)
    primary.complete_write(keys, {}, _CTX, success=True)
    assert manager.commit_hits(keys, positions_for(keys), _CTX) is not None
    manager.on_schedule_end(ScheduleEndContext((), (), ()))
    extra = to_keys([3])
    write = primary.prepare_write(extra, {}, _CTX)
    assert write is not None and write.evicted_keys == keys[:1]
    primary.complete_write(extra, {}, _CTX, success=True)
    primary.batches.clear()

    if on_disk:
        disk.answers[keys[0]] = LookupResult.HIT
    plan = manager.commit_hits(keys, positions_for(keys), _CTX)

    assert primary.batches == [keys]
    assert first.batches == disk.batches == [keys[:1]]
    if on_disk:
        assert plan is not None and not plan.readable
        assert plan.sources == {
            keys[0]: CacheHitSource.DISK,
            keys[1]: CacheHitSource.HOST,
            keys[2]: CacheHitSource.HOST,
        }
    else:
        assert plan is None


def test_commit_checks_eviction_only_for_unpinned_hits(recording_tiers):
    manager, primary, first, _, _ = recording_tiers
    pinned, resident, remote = to_keys(range(3))
    manager.on_new_request(_CTX)
    assert primary.prepare_write([pinned, resident], {}, _CTX)
    primary.complete_write([pinned, resident], {}, _CTX, success=True)
    assert manager.commit_hits([pinned], [16], _CTX) is not None
    first.answers[remote] = LookupResult.HIT

    plan = manager.commit_hits([pinned, resident, remote], [16, 32, 48], _CTX)

    assert plan is not None and not plan.readable
    assert primary.eviction_checks == [resident]


def test_discovery_and_rechecks_share_tier_order_without_double_counting(
    recording_tiers,
):
    manager, _, first, second, peer = recording_tiers
    a, b = to_keys([1, 2])
    first.answers = {a: LookupResult.RETRY, b: LookupResult.HIT}
    second.answers = {a: LookupResult.HIT}
    manager.on_new_request(_CTX)

    assert manager.lookup([a, b], _CTX) == [LookupResult.HIT_PENDING] * 2
    assert manager.commit_hits([a, b], [16, 32], _CTX) is not None

    assert first.batches == [[a, b], [a], [b]]
    assert second.batches == [[a], [a]]
    assert not peer.batches
    stats = manager.get_stats()
    assert stats is not None
    metric = TieringOffloadingMetrics.LOOKUP_KEYS_QUERIED
    assert sum(stats.data["data"][metric].values()) == 5


def test_tier_requiring_pinned_memory_keeps_synchronous_setup():
    from vllm.platforms import current_platform

    config = make_offloading_config(
        extra_config={"async_init": True, "secondary_tiers": [{"type": "fs"}]}
    )
    assert TieringOffloadingSpec(config).async_init == (
        current_platform.is_cuda() or current_platform.is_xpu()
    )
    config.extra_config["secondary_tiers"].append(
        {
            "type": "MetricsSecondaryTierManager",
            "module_path": __name__,
        }
    )
    assert not TieringOffloadingSpec(config).async_init


def test_tiering_spec_collects_secondary_metric_definitions(monkeypatch):
    monkeypatch.setitem(
        SecondaryTierFactory._registry,
        "test_metrics",
        lambda: MetricsSecondaryTierManager,
    )

    metrics = TieringOffloadingSpec.build_metric_definitions(
        {"secondary_tiers": [{"type": "test_metrics"}]}
    )

    metadata = metrics[MetricsSecondaryTierManager.MY_TIER_METRIC]
    assert metadata.documentation == "Number of bytes served by the test tier."
    assert metadata.labelnames == ("tier", "operation")
    assert metrics["active_jobs"].labelnames == ("tier",)
    assert metrics[TieringOffloadingMetrics.CHUNK_QUERIES].labelnames == ("tier",)
    assert metrics[TieringOffloadingMetrics.LOOKUP_SYNC_DELAY].labelnames == ("tier",)
    assert metrics[TieringOffloadingMetrics.LOOKUP_ASYNC_DELAY].labelnames == ("tier",)
    assert metrics[TieringOffloadingMetrics.PROMOTION_JOB_FAILURES].labelnames == (
        "tier",
    )
    assert isinstance(
        metrics[TieringOffloadingMetrics.PROMOTION_ALLOCATION_FAILURES],
        OffloadingCounterMetadata,
    )
    for metric_name in (
        TieringOffloadingMetrics.PRIMARY_WRITE_USAGE_PERC,
        TieringOffloadingMetrics.PRIMARY_READ_USAGE_PERC,
        TieringOffloadingMetrics.ACTIVE_PROMOTION_JOBS,
        TieringOffloadingMetrics.ACTIVE_CASCADE_JOBS,
        TieringOffloadingMetrics.DEFERRED_RELEASE_CHUNKS,
    ):
        assert isinstance(metrics[metric_name], OffloadingGaugeMetadata)
        assert metrics[metric_name].labelnames == ("tier",)


def test_tiering_spec_rejects_secondary_metric_with_reserved_label():
    metric = OffloadingCounterMetadata(documentation="Reads.", labelnames=("tier",))
    with (
        patch.object(
            MetricsSecondaryTierManager,
            "build_metric_definitions",
            return_value={"reads": metric},
        ),
        pytest.raises(ValueError, match="reserved label 'tier'"),
    ):
        tier = {"type": "MetricsSecondaryTierManager", "module_path": __name__}
        TieringOffloadingSpec.build_metric_definitions({"secondary_tiers": [tier]})


def test_tiering_manager_aggregates_secondary_stats(manager_lock):
    mock_region = _mock_mmap_region(5)
    primary_tier = CPUPrimaryTierOffloadingManager(
        num_chunks=5, mmap_region=mock_region
    )
    parent_ctx = _parent_ctx(mock_region.create_kv_memoryview(), manager_lock)
    secondary_tiers = []
    for value in (7, 11):
        tier = MetricsSecondaryTierManager(
            offloading_spec=_MOCK_OFFLOADING_SPEC,
            parent_ctx=parent_ctx,
            tier_type="test_metrics",
        )
        tier.stats = OffloadingStats()
        tier.stats.increase_counter(tier.MY_TIER_METRIC, value, ("read",))
        tier.stats.set_gauge("active_jobs", value)
        secondary_tiers.append(tier)
    manager = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=primary_tier,
        secondary_tiers=secondary_tiers,
    )

    stats = manager.get_stats()

    assert stats is not None
    assert stats.data["data"][MetricsSecondaryTierManager.MY_TIER_METRIC] == {
        ("1:test_metrics", "read"): 7,
        ("2:test_metrics", "read"): 11,
    }
    assert stats.data["data"]["active_jobs"] == {
        ("1:test_metrics",): 7,
        ("2:test_metrics",): 11,
    }

    # The primary tier's cache-usage gauge is always reported, so get_stats()
    # never returns None, but the secondary tier has nothing new to report
    # once its stats have been consumed.
    second_stats = manager.get_stats()
    assert second_stats is not None
    assert MetricsSecondaryTierManager.MY_TIER_METRIC not in second_stats.data["data"]


def _make_deferred_promotion_job(alloc_fn, keys=None):
    if keys is None:
        keys = to_keys([1, 2])
    return TieringTransferJob(
        kind=JobKind.PROMOTION,
        job_id=1,
        req_context=_CTX,
        keys=keys,
        alloc_fn=alloc_fn,
    )


class TestTieringTransferJobPromotion:
    def test_materialization_contract(self):
        """A deferred job is not materialized until materialize(); after a
        successful materialize() the keys/chunk_ids properties return the
        acquired claim.
        """
        keys = to_keys([1, 2])
        chunk_ids = np.array([3, 7], dtype=np.int32)

        job = _make_deferred_promotion_job(
            lambda keys, _positions, ctx: (list(keys), chunk_ids)
        )
        assert not job.is_materialized()
        with pytest.raises(ValueError):
            _ = job.keys
        with pytest.raises(ValueError):
            _ = job.chunk_ids

        assert job.materialize()
        assert list(job.keys) == keys
        assert np.array_equal(job.chunk_ids, chunk_ids)
        assert job.is_materialized()

    def test_alloc_fn_receives_requested_keys_and_ctx(self):
        """alloc_fn is called with exactly the requested keys and req_context."""
        keys = to_keys([10, 20])
        received = {}

        def capturing_alloc(k, _positions, ctx):
            received["keys"] = list(k)
            received["ctx"] = ctx
            return (list(k), np.array([0, 1], dtype=np.int32))

        job = _make_deferred_promotion_job(capturing_alloc, keys=keys)
        job.materialize()

        assert received["keys"] == keys
        assert received["ctx"] is _CTX

    def test_materialize_double_call_raises(self):
        """A second materialize() fails an assert; alloc_fn ran once."""
        call_count = [0]

        def counting_alloc(keys, _positions, ctx):
            call_count[0] += 1
            return (list(keys), np.array([0, 1], dtype=np.int32))

        job = _make_deferred_promotion_job(counting_alloc)
        assert job.materialize()
        assert job.is_materialized()
        with pytest.raises(AssertionError, match="more than once"):
            job.materialize()
        assert call_count[0] == 1


class TestTieringTransferJobCascade:
    def test_claim_available_immediately(self):
        """Cascades are materialized at construction; keys/chunk_ids are
        claim readbacks."""
        keys = to_keys([1])
        chunk_ids = np.array([0], dtype=np.int32)
        job = TieringTransferJob(
            kind=JobKind.STORE,
            job_id=1,
            req_context=_CTX,
            keys=keys,
            chunk_ids=chunk_ids,
        )

        assert list(job.keys) == keys
        assert np.array_equal(job.chunk_ids, chunk_ids)
        assert job.is_materialized()


class TestExampleSecondaryTierManager:
    """Tests for ExampleSecondaryTierManager implementation."""

    def test_basic_store_and_lookup(self):
        """Test basic store and lookup operations."""
        mock_view = memoryview(torch.zeros((10, 16), dtype=torch.int8).numpy())
        tier = ExampleSecondaryTierManager(
            offloading_spec=_MOCK_OFFLOADING_SPEC,
            parent_ctx=_parent_ctx(mock_view),
            tier_type="example",
            custom_param=67,
        )

        # Initially empty
        chunks = to_keys(range(3))
        assert tier.lookup([chunks[0]], _CTX)[0] is LookupResult.MISS

        # Store chunks (simulate with direct insertion for testing)
        tier.chunks[chunks[0]] = True
        tier.chunks[chunks[1]] = True

        # Lookup should find first two chunks
        assert tier.lookup([chunks[0]], _CTX)[0] is LookupResult.HIT
        assert tier.lookup([chunks[1]], _CTX)[0] is LookupResult.HIT

        # Third chunk not present
        assert tier.lookup([chunks[2]], _CTX)[0] is LookupResult.MISS

    def test_config_info_keys_match_the_filled_values(self):
        """A name the declaration misses becomes a dropped label at runtime."""
        mock_view = memoryview(torch.zeros((10, 16), dtype=torch.int8).numpy())
        tier = ExampleSecondaryTierManager(
            offloading_spec=_MOCK_OFFLOADING_SPEC,
            parent_ctx=_parent_ctx(mock_view),
            tier_type="example",
            custom_param=67,
        )
        info = tier.config_info()
        assert tuple(info) == ExampleSecondaryTierManager.config_info_keys({})
        assert info["example_info"] == 67


# What a request-level cascade does with a key already present in the primary
# tier, keyed by what primary lookup says about it. SUPPLY reaches the peer now,
# DEFER is retried next step, DROP is never offered again, permanently so since
# prepare_store counts the key as stored and the scheduler advances past its
# chunk. A new LookupResult has to declare which it is, and the test named
# beside it is where that behavior is actually exercised.
_CASCADE_SUPPLY_BEHAVIOR = {
    # test_cascade_defers_keys_whose_primary_write_is_in_flight, after the
    # writer's complete_store lands.
    LookupResult.HIT: "supply",
    # The same test, before it lands.
    LookupResult.HIT_PENDING: "defer",
    # test_cascade_drops_deferred_keys_whose_primary_write_failed, where the
    # failed write frees the chunk.
    LookupResult.MISS: "drop",
    # test_cascade_rejects_retry_from_primary. The primary tier resolves every
    # key it holds, so RETRY cannot reach the cascade, and parking on it would
    # have no guarantee of draining, which is what makes parking HIT_PENDING
    # safe. It is the one case no real primary tier can produce.
    LookupResult.RETRY: "unreachable",
}


def test_every_lookup_result_has_a_declared_cascade_behavior():
    """A new LookupResult must state what the cascade does with it, rather
    than falling into whichever branch happens to catch it."""
    assert set(_CASCADE_SUPPLY_BEHAVIOR) == set(LookupResult)


def test_factory_forwards_access_mode_to_example_tier():
    """Every built-in secondary tier accepts access_mode, not just fs/obj."""
    region = _mock_mmap_region(1)
    tier = SecondaryTierFactory.create_secondary_tier(
        {"type": "example", "access_mode": "read"},
        _parent_ctx(region.create_kv_memoryview()),
        _MOCK_OFFLOADING_SPEC,
    )
    try:
        assert isinstance(tier, ExampleSecondaryTierManager)
        assert tier.access_mode is OffloadAccessMode.READ
        assert not tier.access_mode.can_write
    finally:
        tier.shutdown()


class TestTieringOffloadingManager:
    """Tests for TieringOffloadingManager."""

    @pytest.fixture
    def manager_setup(self, manager_lock):
        # Create primary tier (CPU-based)
        mock_region = _mock_mmap_region(5)
        self.primary_tier = CPUPrimaryTierOffloadingManager(
            num_chunks=5, mmap_region=mock_region
        )

        mock_view = mock_region.create_kv_memoryview()

        # Create secondary tiers with the primary view
        parent_ctx = _parent_ctx(mock_view, manager_lock)
        self.secondary_tier1 = ExampleSecondaryTierManager(
            offloading_spec=_MOCK_OFFLOADING_SPEC,
            parent_ctx=parent_ctx,
            tier_type="example",
        )
        self.secondary_tier2 = ExampleSecondaryTierManager(
            offloading_spec=_MOCK_OFFLOADING_SPEC,
            parent_ctx=parent_ctx,
            tier_type="example",
        )

        # Create tiered manager
        self.manager = TieringOffloadingManager(
            lock=manager_lock,
            primary_tier=self.primary_tier,
            secondary_tiers=[self.secondary_tier1, self.secondary_tier2],
        )

    def _simulate_on_schedule_end(
        self,
        new_req_ids: list[str] | None = None,
        preempted_req_ids: tuple[str, ...] = (),
    ):
        """Simulate end of scheduler step: lifecycle flush + drain events."""
        ctx = ScheduleEndContext(
            new_req_ids=new_req_ids or [],
            preempted_req_ids=preempted_req_ids,
            live_plan_req_ids=(),
        )
        self.manager.on_schedule_end(ctx)
        list(self.manager.take_events())

    def _start_request(self, req_context: ReqContext = _CTX):
        if req_context.req_id not in self.manager._req_state:
            self.manager.on_new_request(req_context)

    def _commit_promotion(
        self, keys: list[OffloadKey], req_context: ReqContext = _CTX
    ) -> None:
        """Look up `keys` held only by a secondary tier and commit them, which
        queues their promotion."""
        for key in keys:
            assert (
                self.manager.lookup([key], req_context)[0] is LookupResult.HIT_PENDING
            )
        assert (
            self.manager.commit_hits(keys, positions_for(keys), req_context) is not None
        )

    def test_failed_promotion_finalizes_primary_with_failure(self, manager_setup):
        """A failed promotion still finalizes the primary slots with
        success=False; the tier corrects its own verdict."""
        from unittest.mock import patch

        from vllm.v1.kv_offload.tiering.base import JobResult

        self._start_request()
        # Register an in-flight promotion job for tier1 by hand.
        job_id = self.manager._next_job_id()

        def alloc_fn_impl(keys, _positions, ctx):
            self.manager._metrics.on_promotion_allocated(0, 2)
            return keys, np.array([0, 1], dtype=np.int32)

        job = TieringTransferJob(
            kind=JobKind.PROMOTION,
            job_id=job_id,
            req_context=_CTX,
            keys=to_keys([1, 2]),
            alloc_fn=alloc_fn_impl,
        )
        self.manager._register_job(job, 0)
        # Hand-built job: the tier normally redeems the allocation in
        # submit_load; do it here so the job is materialized.
        job.materialize()
        failed = JobResult(job_id=job_id, success=False)
        with (
            patch.object(
                self.secondary_tier1, "get_finished_jobs", return_value=[failed]
            ),
            patch.object(self.primary_tier, "complete_write") as completed,
        ):
            self.manager._process_finished_jobs()
        completed.assert_called_once_with(set(to_keys([1, 2])), {}, _CTX, False)

    def test_promotion_failure_flags_request_while_live(self, manager_setup):
        """A promotion that fails while its request is still live marks the
        request so later lookups do not re-initiate promotions for it."""
        self._start_request()
        job = TieringTransferJob(
            job_id=self.manager._next_job_id(),
            req_context=_CTX,
            keys=to_keys([1, 2]),
            alloc_fn=lambda keys, _positions, ctx: None,
            kind=JobKind.PROMOTION,
        )
        self.manager._register_job(job, 0)
        failed = JobResult(job_id=job.job_id, success=False)
        with patch.object(
            self.secondary_tier1, "get_finished_jobs", return_value=[failed]
        ):
            self.manager._process_finished_jobs()
        assert _CTX.req_id in self.manager._promotion_failed_requests

    def test_promotion_failure_after_finalize_does_not_leak(self, manager_setup):
        """A promotion resolving after its request finalized must not re-add
        the req_id to _promotion_failed_requests: the request state is gone,
        nothing will discard it, and no future promotion can name it."""
        self._start_request()
        job = TieringTransferJob(
            job_id=self.manager._next_job_id(),
            req_context=_CTX,
            keys=to_keys([1, 2]),
            alloc_fn=lambda keys, _positions, ctx: None,
            kind=JobKind.PROMOTION,
        )
        self.manager._register_job(job, 0)

        # No pending stores or cascades, so finalization runs immediately --
        # the in-flight promotion is not part of the finalize gate.
        self.manager.on_request_finished(_CTX)
        assert _CTX.req_id not in self.manager._req_state
        assert _CTX.req_id not in self.manager._promotion_failed_requests

        # The promotion now resolves with allocation failed (e.g. the primary
        # tier reports the request finalized).
        failed = JobResult(job_id=job.job_id, success=False)
        with patch.object(
            self.secondary_tier1, "get_finished_jobs", return_value=[failed]
        ):
            self.manager._process_finished_jobs()

        assert _CTX.req_id not in self.manager._promotion_failed_requests

    def test_successful_promotion_finalizes_primary_with_success(self, manager_setup):
        from unittest.mock import patch

        from vllm.v1.kv_offload.tiering.base import JobResult

        self._start_request()
        job_id = self.manager._next_job_id()

        def alloc_fn_impl(keys, _positions, ctx):
            self.manager._metrics.on_promotion_allocated(0, 1)
            return (keys, np.array([0], dtype=np.int32))

        positions = {to_keys([1])[0]: 16}
        job = TieringTransferJob(
            kind=JobKind.PROMOTION,
            job_id=job_id,
            req_context=_CTX,
            keys=to_keys([1]),
            alloc_fn=alloc_fn_impl,
            positions=positions,
        )

        self.manager._register_job(job, 0)
        job.materialize()

        ok = JobResult(job_id=job_id, success=True)
        with (
            patch.object(self.secondary_tier1, "get_finished_jobs", return_value=[ok]),
            patch.object(self.primary_tier, "complete_write") as completed,
        ):
            self.manager._process_finished_jobs()
        completed.assert_called_once_with(to_keys([1]), positions, _CTX, True)

    def test_on_step_end_reports_tier_events_and_stats(
        self, manager_setup, monkeypatch
    ):
        event = OffloadingEvent(to_keys([1]), Medium.CPU, removed=False)
        stats = OffloadingStats()
        stats.increase_counter(CPUOffloadingMetrics.STORES_SKIPPED)
        monkeypatch.setattr(self.primary_tier, "take_events", lambda: [event])
        monkeypatch.setattr(self.primary_tier, "get_stats", lambda: stats)

        result = self.manager.on_step_end(StepEndContext())

        assert result.events == [event]
        assert result.stats is not None
        assert flatten_stats(result.stats)[CPUOffloadingMetrics.STORES_SKIPPED] == 1

    def test_on_step_end_completes_loads_and_failed_stores(self, manager_setup):
        loaded, failed = to_keys([0]), to_keys([1])
        self.primary_tier.prepare_store(
            loaded, [16], _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        self.primary_tier.complete_store(
            loaded, [16], _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        self._start_request()
        self.manager.prepare_load(loaded, [16], _CTX)
        self.manager.prepare_store(failed, [16], _CTX, trigger=StoreTrigger.ON_COMPUTE)

        self.manager.on_step_end(
            StepEndContext(
                [
                    CompletedTransfer(loaded, [16], _CTX, trigger=None),
                    CompletedTransfer(
                        failed,
                        [16],
                        _CTX,
                        trigger=StoreTrigger.ON_COMPUTE,
                        success=False,
                    ),
                ]
            )
        )

        stats = self.primary_tier.get_stats()
        assert stats is not None
        assert flatten_stats(stats)[CPUOffloadingMetrics.CPU_CACHE_USAGE_PERC] == 0
        assert count_hits(self.primary_tier, failed) == 0

    def test_take_events_aggregates_tier_owned_events(self, manager_setup, monkeypatch):
        primary_event = OffloadingEvent(to_keys([1]), Medium.CPU, removed=False)
        secondary_event1 = OffloadingEvent(to_keys([2]), Medium.STORAGE, removed=False)
        secondary_event2 = OffloadingEvent(to_keys([3]), Medium.STORAGE, removed=True)

        primary_take_events = MagicMock(return_value=[primary_event])
        tier1_take_events = MagicMock(return_value=[secondary_event1])
        tier2_take_events = MagicMock(return_value=[secondary_event2])
        monkeypatch.setattr(self.primary_tier, "take_events", primary_take_events)
        monkeypatch.setattr(self.secondary_tier1, "take_events", tier1_take_events)
        monkeypatch.setattr(self.secondary_tier2, "take_events", tier2_take_events)

        assert list(self.manager.take_events()) == [
            primary_event,
            secondary_event1,
            secondary_event2,
        ]
        primary_take_events.assert_called_once_with()
        tier1_take_events.assert_called_once_with()
        tier2_take_events.assert_called_once_with()

    def test_basic_store_to_primary(self, manager_setup):
        """Test basic store operation to primary tier."""
        chunks = to_keys(range(3))

        # Prepare store
        self._start_request()
        result = self.manager.prepare_store(
            chunks, [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None
        assert len(result.keys_to_store) == 3

        # Complete store
        self.manager.complete_store(
            chunks, [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )

        # Chunks should be in primary tier
        assert count_hits(self.primary_tier, chunks) == 3

    def test_cascade_to_all_secondary_tiers(self, manager_setup, monkeypatch):
        """Test that chunks are cascaded to ALL secondary tiers."""
        chunks = to_keys(range(3))

        tier1_submit_store = MagicMock(wraps=self.secondary_tier1.submit_store)
        tier2_submit_store = MagicMock(wraps=self.secondary_tier2.submit_store)
        monkeypatch.setattr(self.secondary_tier1, "submit_store", tier1_submit_store)
        monkeypatch.setattr(self.secondary_tier2, "submit_store", tier2_submit_store)

        # Store to primary
        self._start_request()
        result = self.manager.prepare_store(
            chunks, [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None

        # Complete store (triggers cascade via submit_store on each tier)
        self.manager.complete_store(
            chunks, [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )

        # submit_store was called once per secondary tier
        tier1_submit_store.assert_called_once()
        tier2_submit_store.assert_called_once()

        # Chunks should be in both secondary tiers
        assert self.secondary_tier1.get_num_chunks() == 3
        assert self.secondary_tier2.get_num_chunks() == 3

        # Verify chunks are present
        assert all(
            self.secondary_tier1.lookup([c], _CTX)[0] is LookupResult.HIT
            for c in chunks
        )
        assert all(
            self.secondary_tier2.lookup([c], _CTX)[0] is LookupResult.HIT
            for c in chunks
        )

    def test_failed_secondary_store_releases_pin_and_finalizes_request(
        self, manager_setup, monkeypatch
    ):
        """A store reported as failed still releases its primary pin and lets
        the request finalize."""
        chunks = to_keys(range(3))
        self._start_request()
        assert (
            self.manager.prepare_store(
                chunks, [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        self.manager.on_request_finished(_CTX)

        def submit_store_reporting_failure(job_metadata):
            self.secondary_tier1.completed_jobs.append(
                JobResult(job_id=job_metadata.job_id, success=False)
            )

        monkeypatch.setattr(
            self.secondary_tier1, "submit_store", submit_store_reporting_failure
        )
        self.manager.complete_store(
            chunks,
            [16, 32, 48],
            _CTX,
            trigger=StoreTrigger.ON_COMPUTE,
            success=True,
        )

        assert _CTX.req_id not in self.manager._req_state
        assert not any(self.primary_tier.is_evictable(key) for key in chunks)

        self._simulate_on_schedule_end()
        self._simulate_on_schedule_end()

        assert self.manager._jobs == {}
        assert all(self.primary_tier.is_evictable(key) for key in chunks)
        self.manager.reset_cache()

    def test_read_only_tier_is_never_stored_to(self, manager_setup, monkeypatch):
        """A tier that cannot write gets no store job, so no primary chunk is
        pinned for a transfer that would never complete."""
        self.secondary_tier1.access_mode = OffloadAccessMode.READ
        tier1_submit_store = MagicMock(wraps=self.secondary_tier1.submit_store)
        monkeypatch.setattr(self.secondary_tier1, "submit_store", tier1_submit_store)
        chunks = to_keys(range(3))

        self._start_request()
        result = self.manager.prepare_store(
            chunks, [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None
        self.manager.complete_store(
            chunks, [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )

        tier1_submit_store.assert_not_called()
        assert self.secondary_tier1.get_num_chunks() == 0
        assert self.secondary_tier2.get_num_chunks() == 3
        # Only the writable tier pins the chunks.
        for key in chunks:
            chunk = self.primary_tier._policy.get(key)
            assert chunk is not None
            assert chunk.ref_cnt == 1

    def test_write_only_tier_is_never_looked_up(self, manager_setup, monkeypatch):
        """The manager does not query a tier that cannot read, so a write-only
        tier never serves a load."""
        chunk = to_keys([1])[0]
        self.secondary_tier1.access_mode = OffloadAccessMode.WRITE
        self.secondary_tier1.chunks[chunk] = True
        tier1_lookup = MagicMock(wraps=self.secondary_tier1.lookup)
        monkeypatch.setattr(self.secondary_tier1, "lookup", tier1_lookup)

        self._start_request()
        result = self.manager.lookup([chunk], _CTX)[0]

        tier1_lookup.assert_not_called()
        assert result is LookupResult.MISS

    def test_ref_cnt_protection_during_cascade(self, manager_setup):
        """Test that ref_cnt protects chunks during cascade."""
        chunks = to_keys(range(3))

        # Store to primary
        self._start_request()
        result = self.manager.prepare_store(
            chunks, [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None
        self.manager.complete_store(
            chunks, [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )

        # After complete_store, chunks should have ref_cnt > 0
        # (one for each secondary tier)
        for key in chunks:
            chunk = self.primary_tier._policy.get(key)
            assert chunk is not None
            # ref_cnt should be 2 (one for each secondary tier)
            assert chunk.ref_cnt == 2

        # End of step 1: _maybe_process_finished_jobs() was already called by
        # prepare_store() above (setting the per-step flag), so on_schedule_end()
        # does NOT poll get_finished_jobs() again — cascade completions remain
        # unprocessed until the next step.
        self._simulate_on_schedule_end()

        # ref_cnt still held: cascade jobs finished (sync tier) but haven't
        # been polled yet because the per-step guard skipped the second call.
        for key in chunks:
            chunk = self.primary_tier._policy.get(key)
            assert chunk is not None
            assert chunk.ref_cnt == 2

        # Secondary tiers have completed jobs waiting to be drained
        assert len(self.secondary_tier1.completed_jobs) > 0
        assert len(self.secondary_tier2.completed_jobs) > 0

        # End of step 2: flag was reset, so _maybe_process_finished_jobs()
        # runs and processes the cascade completions (complete_read → ref_cnt--)
        self._simulate_on_schedule_end()

        # After cascade completes, ref_cnt should be 0
        for key in chunks:
            chunk = self.primary_tier._policy.get(key)
            assert chunk is not None
            assert chunk.ref_cnt == 0

        # All completed jobs have been drained
        assert len(self.secondary_tier1.completed_jobs) == 0
        assert len(self.secondary_tier2.completed_jobs) == 0

    def test_drain_stores_tail_after_prefix_reaches_secondary(self, manager_setup):
        """A request larger than primary drains all chunks once prefixes cascade."""
        chunks = to_keys(range(12))
        positions = positions_for(chunks)
        ctx = ReqContext(req_id="drain-to-secondary")
        self._start_request(ctx)

        for start in range(0, len(chunks), 4):
            offer = chunks[start : start + 4]
            offer_positions = positions[start : start + 4]
            result = self.manager.prepare_store(
                offer, offer_positions, ctx, trigger=StoreTrigger.ON_COMPUTE, drain=True
            )
            assert result is not None
            assert result.keys_to_store == offer
            assert result.keys_to_retry == []
            self.manager.complete_store(
                result.keys_to_store,
                offer_positions,
                ctx,
                trigger=StoreTrigger.ON_COMPUTE,
            )
            self._simulate_on_schedule_end()
        self._simulate_on_schedule_end()

        for tier in (self.secondary_tier1, self.secondary_tier2):
            assert all(
                result is LookupResult.HIT for result in tier.lookup(chunks, ctx)
            )

    @pytest.mark.parametrize("cascade_state", ["read_only", "write_only", "skipped"])
    def test_drain_keeps_prefix_without_readwrite_secondary(
        self, manager_setup, cascade_state, monkeypatch
    ):
        """Drain protection remains when no tier can cascade readably."""
        if cascade_state == "read_only":
            self.secondary_tier1.access_mode = OffloadAccessMode.READ
            self.secondary_tier2.access_mode = OffloadAccessMode.READ
        elif cascade_state == "write_only":
            self.secondary_tier1.access_mode = OffloadAccessMode.WRITE
            self.secondary_tier2.access_mode = OffloadAccessMode.WRITE
        else:
            for tier in (self.secondary_tier1, self.secondary_tier2):
                monkeypatch.setattr(
                    tier,
                    "on_new_request",
                    lambda _: SecondaryTierRequestContext(receives_stores=False),
                )

        ctx = ReqContext(req_id=f"drain-{cascade_state}")
        prefix = to_keys(range(5))
        tail = to_keys([5])
        self._start_request(ctx)
        result = self.manager.prepare_store(
            prefix, positions_for(prefix), ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None
        self.manager.complete_store(
            prefix, positions_for(prefix), ctx, trigger=StoreTrigger.ON_COMPUTE
        )

        result = self.manager.prepare_store(
            tail, [96], ctx, trigger=StoreTrigger.ON_COMPUTE, drain=True
        )
        assert result is not None
        assert result.keys_to_store == []
        assert result.keys_to_retry == tail
        assert result.evicted_keys == []
        assert all(
            result is LookupResult.HIT
            for result in self.primary_tier.lookup(prefix, ctx)
        )

    def test_lookup_from_primary(self, manager_setup):
        """Test lookup when chunks are in primary tier."""
        chunks = to_keys(range(3))

        # Store chunks
        self._start_request()
        self.manager.prepare_store(
            chunks, [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        self.manager.complete_store(
            chunks, [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )

        # Lookup should find all chunks in primary
        assert count_hits(self.manager, chunks) == 3

    def test_promotion_batch_larger_than_primary_capacity(self, manager_setup):
        """Lookup reports every secondary-only key whatever the primary has
        room for; a commit that cannot fit its promotions is refused whole,
        and one that fits is accepted.
        """
        keys = to_keys(range(15))
        for key in keys:
            self.secondary_tier1.chunks[key] = True

        self._start_request()
        for _ in range(2):
            assert list(self.manager.lookup(keys, _CTX)) == [
                LookupResult.HIT_PENDING
            ] * len(keys)
        # Lookup only discovers.
        assert not self.manager._pending_load_submissions

        with patch.object(
            self.secondary_tier1, "lookup", wraps=self.secondary_tier1.lookup
        ) as lookup:
            for _ in range(2):
                assert self.manager.commit_hits(keys, positions_for(keys), _CTX) is None
            # One batched lookup tells that the set needs a promotion, which
            # counts the request.
            lookup.assert_called_once()
        assert not self.manager._pending_load_submissions
        fitting = keys[:5] + keys[:1]
        assert (
            self.manager.commit_hits(fitting, positions_for(fitting), _CTX) is not None
        )

        self._simulate_on_schedule_end()
        assert count_hits(self.manager, keys[:5]) == 5

    def test_lookup_does_not_gate_on_the_promotion_budget(self, manager_setup):
        """Lookup reports every secondary copy on each walk; the budget is
        only metered in commit_hits."""
        keys = to_keys(range(6))
        for key in keys:
            self.secondary_tier1.chunks[key] = True

        self._start_request()
        assert list(self.manager.lookup(keys, _CTX)) == [
            LookupResult.HIT_PENDING
        ] * len(keys)

    def test_lookup_queries_each_tier_with_the_unresolved_keys(
        self, manager_setup, monkeypatch
    ):
        """Each tier sees only the keys the earlier tiers did not answer."""
        hit_primary, hit_first, hit_second, missing = to_keys([50, 51, 52, 53])
        self._start_request()
        trigger = StoreTrigger.ON_COMPUTE
        self.manager.prepare_store([hit_primary], [16], _CTX, trigger=trigger)
        self.manager.complete_store(
            [hit_primary], [16], _CTX, trigger=trigger, success=True
        )
        self.secondary_tier1.chunks[hit_first] = True
        self.secondary_tier2.chunks[hit_second] = True
        first_lookup = MagicMock(wraps=self.secondary_tier1.lookup)
        second_lookup = MagicMock(wraps=self.secondary_tier2.lookup)
        monkeypatch.setattr(self.secondary_tier1, "lookup", first_lookup)
        monkeypatch.setattr(self.secondary_tier2, "lookup", second_lookup)

        results = list(
            self.manager.lookup([hit_primary, hit_first, hit_second, missing], _CTX)
        )

        assert results == [
            LookupResult.HIT,
            LookupResult.HIT_PENDING,
            LookupResult.HIT_PENDING,
            LookupResult.MISS,
        ]
        assert first_lookup.call_args.args[0] == [hit_first, hit_second, missing]
        assert second_lookup.call_args.args[0] == [hit_second, missing]

    def test_retry_carries_to_a_later_tier(self, manager_setup, monkeypatch):
        """A tier that has not converged does not hide a later tier's hit."""
        key = to_keys([54])[0]
        self.secondary_tier2.chunks[key] = True
        self._start_request()
        monkeypatch.setattr(
            self.secondary_tier1,
            "lookup",
            lambda keys, ctx: [LookupResult.RETRY] * len(keys),
        )

        assert list(self.manager.lookup([key], _CTX)) == [LookupResult.HIT_PENDING]

    def test_each_tier_gets_a_key_report_once(self, manager_setup, monkeypatch):
        """The manager forwards a report, and storing or committing the keys
        does not repeat it."""
        calls = []
        tiers = (self.secondary_tier1, self.secondary_tier2)
        for tier in tiers:
            monkeypatch.setattr(
                tier,
                "on_request_keys",
                lambda *args, tier=tier: calls.append((tier, *args)),
            )
        self._start_request()
        keys, positions = to_keys(range(2)), [16, 32]
        trigger = StoreTrigger.ON_COMPUTE
        self.manager.on_request_keys(keys, positions, _CTX)
        self.manager.prepare_store(keys, positions, _CTX, trigger=trigger)
        self.manager.complete_store(
            keys, positions, _CTX, trigger=trigger, success=True
        )
        self._simulate_on_schedule_end()
        assert self.manager.commit_hits(keys, positions, _CTX) is not None
        assert calls == [(tier, keys, positions, _CTX) for tier in tiers]

    def test_a_key_report_reaches_the_leases_of_the_primary_tier(self, manager_setup):
        """A lease retains a reported key that is stored after its request."""
        early, *others = to_keys(range(6))
        turn = ReqContext(
            req_id="turn",
            kv_hints=KvHintsEnvelope(
                "0.1", "m", [KvHintAction("a", "cpu.retain", "1.0", {"lease_id": "L"})]
            ),
        )
        self._start_request(turn)
        self.manager.on_request_keys([early], [16], turn)
        self.manager.on_request_finished(turn)

        self._start_request()
        for key in (early, *others[:4]):
            self._write_primary([key])
        # early is the oldest of the five chunks that fill the primary.
        result = self.primary_tier.prepare_write(others[4:], {}, _CTX)
        assert result is not None and result.evicted_keys == others[:1]

    def test_promotions_share_the_primary_space_across_requests(self, manager_setup):
        """A promotion queued for one request holds its room until it claims a
        slot, so another request's commit cannot count the same room."""
        first, second = to_keys(range(3)), to_keys(range(3, 6))
        for key in [*first, *second]:
            self.secondary_tier1.chunks[key] = True
        other = ReqContext(req_id="other")
        self._start_request()
        self._start_request(other)

        assert self.manager.commit_hits(first, [16, 32, 48], _CTX) is not None
        assert self.manager.commit_hits(second, [16, 32, 48], other) is None
        assert self.manager.commit_hits(second[:2], [16, 32], other) is not None

    def test_request_without_promotion_space_counts_once(self, manager_setup):
        """A request whose promotions have no space counts once, however often it
        asks and also if admitted ones lose their space later. One that only waits
        on another request's promotions does not count."""
        failed_requests = TieringOffloadingMetrics.PROMOTION_FAILED_REQUESTS

        def take_counters() -> tuple[float, float]:
            """Requests without space and admitted promotions that lost theirs."""
            stats = self.manager.get_stats()
            values = {} if stats is None else flatten_stats(stats)
            return (
                values.get(f"{failed_requests}:{('no_space',)}", 0),
                values.get(TieringOffloadingMetrics.PROMOTION_ALLOCATION_FAILURES, 0),
            )

        resident, secondary = to_keys(range(3)), to_keys(range(3, 9))
        absent = to_keys([20])
        late, waiting = ReqContext(req_id="late"), ReqContext(req_id="waiting")
        for ctx in (_CTX, late, waiting):
            self._start_request(ctx)
        self._write_primary(resident, waiting)
        for key in secondary:
            self.secondary_tier1.chunks[key] = True

        # The primary has 5 slots, so six promotions never fit.
        positions = positions_for(secondary)
        assert self.manager.commit_hits(secondary, positions, _CTX) is None
        assert self.manager.commit_hits(secondary, positions, _CTX) is None
        assert self.manager.commit_hits(secondary[:3], positions[:3], _CTX) is not None
        # The three queued promotions leave space for two more.
        assert self.manager.commit_hits(secondary[3:], positions[3:], late) is None
        # Neither a set that fits nor one that never does needs its own promotion,
        # also if no tier has one of its keys.
        for plan in (
            secondary[:2] + resident,
            secondary[:3] + resident,
            secondary[:3] + resident + absent,
        ):
            assert self.manager.commit_hits(plan, positions_for(plan), waiting) is None
        assert take_counters() == (2, 0)

        # Writes take the slots that _CTX's promotions were admitted for.
        writes = to_keys(range(9, 14))
        assert self.primary_tier.prepare_write(writes, {}, waiting) is not None
        self._simulate_on_schedule_end()
        self._simulate_on_schedule_end()
        assert take_counters() == (0, 1)

    def test_refused_recommit_drops_the_plans_queued_promotions(self, manager_setup):
        """A refused re-commit drops the promotions the plan queued, so their
        room is free for another request."""
        first, more = to_keys(range(3)), to_keys(range(3, 9))
        combined = first + more
        for key in combined:
            self.secondary_tier1.chunks[key] = True
        other = ReqContext(req_id="other")
        self._start_request()
        self._start_request(other)

        assert self.manager.commit_hits(first, [16, 32, 48], _CTX) is not None
        assert self.manager.commit_hits(combined, positions_for(combined), _CTX) is None
        assert (
            self.manager.commit_hits(more[:5], [16, 32, 48, 64, 80], other) is not None
        )

    @pytest.mark.parametrize("req_id", [_CTX.req_id, "other"])
    def test_plan_must_fit_the_queued_promotions_it_waits_on(
        self, manager_setup, req_id
    ):
        """Residents need room beside the promotions, whichever request queued them."""
        resident, secondary = to_keys(range(3)), to_keys(range(3, 6))
        waiter = ReqContext(req_id=req_id)
        self._start_request()
        self._start_request(waiter)
        self._write_primary(resident, _CTX)
        for key in secondary:
            self.secondary_tier1.chunks[key] = True

        # The primary has 5 slots.
        assert self.manager.commit_hits(secondary, [16, 32, 48], _CTX) is not None
        plan = secondary + resident
        assert self.manager.commit_hits(plan, positions_for(plan), waiter) is None
        plan = secondary + resident[:2]
        assert self.manager.commit_hits(plan, positions_for(plan), waiter) is not None

    def test_unchanged_recommit_keeps_its_plan_when_room_shrinks(self, manager_setup):
        """An unchanged retry keeps its plan when another request's pins take its
        room: they may be released before its promotions claim slots."""
        resident, secondary = to_keys(range(3)), to_keys(range(3, 6))
        other = ReqContext(req_id="other")
        self._start_request()
        self._start_request(other)
        self._write_primary(resident, other)
        for key in secondary:
            self.secondary_tier1.chunks[key] = True

        assert self.manager.commit_hits(secondary, [16, 32, 48], _CTX) is not None
        assert self.manager.commit_hits(resident, [16, 32, 48], other) is not None
        assert self.manager.commit_hits(secondary, [16, 32, 48], _CTX) is not None

    def test_shrinking_recommit_drops_the_promotions_of_dropped_keys(
        self, manager_setup
    ):
        """A re-commit that drops keys drops their queued promotions too."""
        first, more = to_keys(range(3)), to_keys(range(3, 8))
        for key in [*first, *more]:
            self.secondary_tier1.chunks[key] = True
        other = ReqContext(req_id="other")
        self._start_request()
        self._start_request(other)

        assert self.manager.commit_hits(first, [16, 32, 48], _CTX) is not None
        assert self.manager.commit_hits(more[:2], [16, 32], _CTX) is not None
        assert self.manager.commit_hits(more[2:], [48, 64, 80], other) is not None

    def test_refused_recommit_keeps_a_promotion_another_plan_waits_on(
        self, manager_setup
    ):
        """A promotion another request's plan reuses stays queued when the
        request that queued it drops it."""
        first, more = to_keys(range(3)), to_keys(range(3, 9))
        combined = first + more
        for key in combined:
            self.secondary_tier1.chunks[key] = True
        other = ReqContext(req_id="other")
        self._start_request()
        self._start_request(other)

        assert self.manager.commit_hits(first, [16, 32, 48], _CTX) is not None
        assert self.manager.commit_hits(first[:1], [16], other) is not None
        assert self.manager.commit_hits(combined, positions_for(combined), _CTX) is None
        self._simulate_on_schedule_end()
        assert self.primary_tier.lookup([first[0]], other)[0] is not LookupResult.MISS

    def test_store_of_a_queued_promotion_holds_its_room(self, manager_setup):
        """A store that writes keys queued for promotion holds their slots,
        so admission does not count that room twice."""
        queued, wanted = to_keys(range(3)), to_keys(range(3, 5))
        for key in [*queued, *wanted]:
            self.secondary_tier1.chunks[key] = True
        other = ReqContext(req_id="other")
        self._start_request()
        self._start_request(other)

        assert self.manager.commit_hits(queued, [16, 32, 48], _CTX) is not None
        trigger = StoreTrigger.ON_COMPUTE
        assert self.manager.prepare_store(queued, [16, 32, 48], other, trigger=trigger)
        assert self.manager.commit_hits(wanted, [64, 80], other) is not None

    def test_failed_promotion_submit_frees_its_room(self, manager_setup, monkeypatch):
        """A promotion whose submit raises gives back the room it held."""
        first, second = to_keys(range(3)), to_keys(range(3, 6))
        for key in [*first, *second]:
            self.secondary_tier1.chunks[key] = True
        other = ReqContext(req_id="other")
        self._start_request()
        self._start_request(other)

        def submit_raising(job_metadata):
            raise RuntimeError("submit failed")

        monkeypatch.setattr(self.secondary_tier1, "submit_load", submit_raising)
        assert self.manager.commit_hits(first, [16, 32, 48], _CTX) is not None
        with pytest.raises(RuntimeError, match="submit failed"):
            self._simulate_on_schedule_end()
        assert self.manager.commit_hits(second, [16, 32, 48], other) is not None

    def test_lookups_reserve_no_room_for_promotions(self, manager_setup):
        """Lookups reserve nothing: evictable chunks the walk saw outside the
        committed set are room for the commit's promotions."""
        resident = to_keys(range(5))
        secondary = to_keys([5])[0]
        self.secondary_tier1.chunks[secondary] = True

        self._start_request()
        trigger = StoreTrigger.ON_COMPUTE
        self.manager.prepare_store(
            resident, [16, 32, 48, 64, 96], _CTX, trigger=trigger
        )
        self.manager.complete_store(
            resident, [16, 32, 48, 64, 96], _CTX, trigger=trigger, success=True
        )
        # Let the cascade copies finish so they hold no primary references.
        self._simulate_on_schedule_end()
        self.manager._process_finished_jobs()
        assert all(self.primary_tier.is_evictable(key) for key in resident)

        walk = [*resident[:4], secondary, resident[4]]
        results = list(self.manager.lookup(walk, _CTX))
        assert results[4] is LookupResult.HIT_PENDING
        # A sliding-window group loads only the tail of what it walked.
        assert (
            self.manager.commit_hits([secondary, resident[4]], [80, 96], _CTX)
            is not None
        )

    @pytest.mark.parametrize(
        "source",
        [CacheHitSource.EXTERNAL_UNSPECIFIED, CacheHitSource.DISK, CacheHitSource.P2P],
    )
    def test_promotion_from_secondary(self, manager_setup, monkeypatch, source):
        """Test promotion of chunks from secondary to primary tier."""
        monkeypatch.setattr(ExampleSecondaryTierManager, "cache_hit_source", source)
        chunks = to_keys(range(3))
        self._start_request()

        # Manually add chunks to secondary tier (simulate previous cascade)
        for chunk in chunks:
            self.secondary_tier1.chunks[chunk] = True

        original_submit_load = self.secondary_tier1.submit_load

        def submit_load(job_metadata):
            assert job_metadata.job_id in self.manager._jobs
            original_submit_load(job_metadata)

        self.secondary_tier1.submit_load = submit_load  # type: ignore[method-assign]

        self._start_request()

        # Commit the chunks to initiate promotion for all of them
        self._commit_promotion(chunks)

        # End of step 1: flushes deferred submit_load() calls
        self._simulate_on_schedule_end()

        # End of step 2: processes the completed promotion jobs
        self._simulate_on_schedule_end()

        stats = self.manager.get_stats()
        assert stats is not None
        reduced = flatten_stats(stats)
        assert (
            reduced[
                histogram_count_key(
                    TieringOffloadingMetrics.PROMOTION_LATENCY,
                    ("1:example", "success"),
                )
            ]
            == 1
        )

        # Now chunks should be in primary tier
        assert count_hits(self.primary_tier, chunks) == 3

        # Next lookup should succeed
        assert count_hits(self.manager, chunks) == 3

        # The request that caused the promotion retains the secondary origin.
        assert self.manager.commit_hits(
            chunks, [16, 32, 48], _CTX
        ).sources == dict.fromkeys(chunks, source)

        # A later request sees the chunks as ordinary host-memory primary hits.
        later_context = ReqContext(req_id="later")
        self.manager.on_new_request(later_context)
        assert all(
            self.manager.lookup([chunk], later_context)[0] is LookupResult.HIT
            for chunk in chunks
        )
        assert self.manager.commit_hits(
            chunks, [16, 32, 48], later_context
        ).sources == dict.fromkeys(chunks, CacheHitSource.HOST)

    def test_finished_request_drops_queued_promotion(self, manager_setup):
        """A finished request's already-submitted promotion runs to
        completion, while its queued-but-unsubmitted promotion is dropped
        outright. No promotion book-keeping is left behind."""
        req1_chunk, req2_chunk = to_keys([1, 2])
        self.secondary_tier1.chunks[req1_chunk] = True
        self.secondary_tier1.chunks[req2_chunk] = True

        req1_ctx = ReqContext(req_id="req1")
        self._start_request(req1_ctx)
        self._commit_promotion([req1_chunk], req1_ctx)

        # Synchronous tier: the flush submits and materializes req1's
        # promotion; its completion is not reaped yet.
        self._simulate_on_schedule_end()

        # req2's promotion is still queued when the requests finish: no
        # schedule end runs between its commit and finalization.
        req2_ctx = ReqContext(req_id="req2")
        self._start_request(req2_ctx)
        self._commit_promotion([req2_chunk], req2_ctx)

        # Both requests finish: req1's promotion is submitted and
        # materialized, req2's is queued.
        self.manager.on_request_finished(req1_ctx)
        self.manager.on_request_finished(req2_ctx)

        # req2's queued promotion is dropped outright.
        assert not self.manager._pending_load_submissions

        # req1's submitted promotion runs to completion despite the
        # finalization.
        self._simulate_on_schedule_end()
        assert count_hits(self.primary_tier, [req1_chunk]) == 1
        assert not self.manager._jobs
        assert not self.manager.has_pending_work()

    @pytest.mark.parametrize(
        "source",
        [CacheHitSource.EXTERNAL_UNSPECIFIED, CacheHitSource.DISK, CacheHitSource.P2P],
    )
    @pytest.mark.parametrize(
        ("successful_indices", "expected_results"),
        [
            (
                (0, 2),
                [LookupResult.HIT, LookupResult.MISS, LookupResult.HIT],
            ),
            (
                None,
                [LookupResult.MISS, LookupResult.MISS, LookupResult.MISS],
            ),
        ],
        ids=["partial", "legacy-full-failure"],
    )
    def test_failed_promotion_keeps_only_successful_chunks(
        self, manager_setup, monkeypatch, source, successful_indices, expected_results
    ):
        monkeypatch.setattr(ExampleSecondaryTierManager, "cache_hit_source", source)
        chunks = to_keys(range(3))
        self._start_request()
        for chunk in chunks:
            self.secondary_tier1.chunks[chunk] = True

        def submit_partial(job_metadata: TransferJob) -> None:
            assert job_metadata.materialize()
            successful_keys = (
                None
                if successful_indices is None
                else tuple(chunks[i] for i in successful_indices)
            )
            self.secondary_tier1.completed_jobs.append(
                JobResult(
                    job_id=job_metadata.job_id,
                    success=False,
                    successful_keys=successful_keys,
                )
            )

        monkeypatch.setattr(self.secondary_tier1, "submit_load", submit_partial)

        self._start_request()
        self._commit_promotion(chunks)

        self._simulate_on_schedule_end()
        self._simulate_on_schedule_end()

        assert list(self.primary_tier.lookup(chunks, _CTX)) == expected_results
        expected_source_keys = (
            set()
            if successful_indices is None
            else {chunks[i] for i in successful_indices}
        )
        # The plan keeps the provenance of the chunks that landed only.
        assert self.manager._req_state[_CTX.req_id].plan_sources == dict.fromkeys(
            expected_source_keys, source
        )
        assert self.manager._req_state[_CTX.req_id].commit_pins == set()

    def _promote_with_deferred_release(
        self, monkeypatch, chunks, successful_indices=(), preset=False
    ) -> list[threading.Event]:
        """Promote `chunks` from tier1 into a failure with a deferred release.

        Returns the events the tier reported; setting one releases its job.
        """
        for chunk in chunks:
            self.secondary_tier1.chunks[chunk] = True
        events: list[threading.Event] = []

        def submit_deferring(job_metadata: TransferJob) -> None:
            assert job_metadata.materialize()
            event = threading.Event()
            if preset:
                event.set()
            events.append(event)
            self.secondary_tier1.completed_jobs.append(
                JobResult(
                    job_id=job_metadata.job_id,
                    success=False,
                    successful_keys=tuple(chunks[i] for i in successful_indices)
                    or None,
                    deferred_release=event,
                )
            )

        monkeypatch.setattr(self.secondary_tier1, "submit_load", submit_deferring)
        self._commit_promotion(chunks)
        self._simulate_on_schedule_end()
        self._simulate_on_schedule_end()
        return events

    def _reduced_stats(self) -> dict[str, int | float]:
        stats = self.manager.get_stats()
        assert stats is not None
        return flatten_stats(stats)

    def _release(self, events: list[threading.Event]) -> None:
        for event in events:
            event.set()
        self.manager._process_finished_jobs()

    def test_deferred_release_misses_but_holds_chunks_until_released(
        self, manager_setup, monkeypatch
    ):
        """A deferred release fails the keys at once but keeps their chunks out
        of the pool until the tier sets the event."""
        self._start_request()
        chunks = to_keys(range(2))
        free_before = self.primary_tier._get_num_free_chunks()

        events = self._promote_with_deferred_release(monkeypatch, chunks)

        assert len(events) == 1
        assert list(self.primary_tier.lookup(chunks, _CTX)) == [
            LookupResult.MISS,
            LookupResult.MISS,
        ]
        assert self.primary_tier.num_deferred_release_chunks == 2
        assert self.primary_tier._get_num_free_chunks() == free_before - 2
        assert self.manager.has_pending_work()
        self.manager._process_finished_jobs()
        assert self.primary_tier.num_deferred_release_chunks == 2
        reduced = self._reduced_stats()
        label = self.manager._metrics.tier_label(0)
        assert (
            reduced[f"{TieringOffloadingMetrics.DEFERRED_RELEASE_CHUNKS}:{label}"] == 2
        )
        hold = TieringOffloadingMetrics.DEFERRED_RELEASE_HOLD
        assert not has_histogram_count(reduced, hold)

        self._release(events)

        reduced = self._reduced_stats()
        assert reduced[histogram_count_key(hold, label)] == 1

        assert self.primary_tier.num_deferred_release_chunks == 0
        assert self.primary_tier._get_num_free_chunks() == free_before
        assert self.primary_tier._num_write_pending_chunks == 0
        assert not self.manager._deferred_releases

    def test_deferred_release_restore_gets_a_fresh_chunk(
        self, manager_setup, monkeypatch
    ):
        """A key whose old chunk awaits release can be stored again, into a
        different chunk the late writer cannot touch."""
        self._start_request()
        chunk = to_keys([7])
        events = self._promote_with_deferred_release(monkeypatch, chunk)
        ((held,),) = (d.chunk_ids for d in self.manager._deferred_releases.values())

        output = self.primary_tier.prepare_write(chunk, {}, _CTX)
        assert output is not None
        assert isinstance(output.store_spec, CPULoadStoreSpec)
        assert list(output.store_spec.chunk_ids) != [held]
        self.primary_tier.complete_write(chunk, {}, _CTX, True)

        self._release(events)
        assert self.primary_tier.lookup([chunk[0]], _CTX)[0] is LookupResult.HIT

    def test_deferred_release_partial_failure_holds_only_failed_chunks(
        self, manager_setup, monkeypatch
    ):
        self._start_request()
        chunks = to_keys(range(3))
        events = self._promote_with_deferred_release(
            monkeypatch, chunks, successful_indices=(0,)
        )

        assert self.primary_tier.lookup([chunks[0]], _CTX)[0] is LookupResult.HIT
        assert self.primary_tier.num_deferred_release_chunks == 2
        self._release(events)
        assert self.primary_tier.num_deferred_release_chunks == 0

    def test_deferred_release_drops_leased_key_from_retained_set(
        self, manager_setup, monkeypatch
    ):
        """A failed promotion of a leased key must leave the retained set, or
        get_stats() trips `retained <= resident` once its chunk is freed."""
        leased = to_keys([9])
        retain = KvHintAction(
            "a", "cpu.retain", "1.0", {"lease_id": "L1", "ttl_s": 600.0}
        )
        ctx = ReqContext(
            "leaser",
            kv_hints=KvHintsEnvelope("0.1", "m1", [retain]),
        )
        self.manager.on_new_request(ctx)
        self.manager.prepare_store(leased, [16], ctx, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.complete_store(leased, [16], ctx, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.on_request_finished(ctx)
        self._simulate_on_schedule_end()
        assert self._reduced_stats()[CPUOffloadingMetrics.CPU_CACHE_RETAINED_PERC] > 0

        # Filling the pool evicts the leased key; the lease still names it.
        self._start_request()
        output = self.manager.prepare_store(
            to_keys(range(5)),
            [16, 32, 48, 64, 80],
            _CTX,
            trigger=StoreTrigger.ON_COMPUTE,
        )
        assert output is not None and output.evicted_keys == leased
        self.manager.complete_store(
            to_keys(range(5)),
            [16, 32, 48, 64, 80],
            _CTX,
            trigger=StoreTrigger.ON_COMPUTE,
        )
        self._simulate_on_schedule_end()

        self._release(self._promote_with_deferred_release(monkeypatch, leased))

        assert self._reduced_stats()[CPUOffloadingMetrics.CPU_CACHE_RETAINED_PERC] == 0

    def test_deferred_release_already_set_with_result(self, manager_setup, monkeypatch):
        """An event already set when its result is reported releases in the
        same poll round."""
        self._start_request()
        self._promote_with_deferred_release(monkeypatch, to_keys(range(2)), preset=True)
        assert self.primary_tier.num_deferred_release_chunks == 0
        assert not self.manager._deferred_releases

    def test_defer_write_release_asserts_on_non_pending_key(self, manager_setup):
        """Every failed key must still be pending: a ready or missing key
        means a chunk the tier may still write to would go unheld."""
        self._start_request()
        chunk = to_keys([5])
        assert self.primary_tier.prepare_write(chunk, {}, _CTX) is not None
        self.primary_tier.complete_write(chunk, {}, _CTX, True)
        with pytest.raises(AssertionError, match="is not a pending write"):
            self.primary_tier.defer_write_release(chunk)
        with pytest.raises(AssertionError, match="is not a pending write"):
            self.primary_tier.defer_write_release(to_keys([6]))

    def test_reset_after_deferred_release_succeeds(self, manager_setup, monkeypatch):
        """drain_jobs() completing the deferred release lets reset_cache proceed."""
        self._start_request()
        events = self._promote_with_deferred_release(monkeypatch, to_keys(range(2)))

        def drain_jobs() -> None:
            for event in events:
                event.set()

        monkeypatch.setattr(self.secondary_tier1, "drain_jobs", drain_jobs)
        self.manager.reset_cache()
        assert self.primary_tier.num_deferred_release_chunks == 0

    def test_lookup_reports_sync_delay_for_resolved_lookups(self, manager_setup):
        """Resolved lookups report one sync delay sample per tier and chunk."""
        self._start_request()
        chunks = to_keys(range(2))

        # No tier has these chunks: they resolve immediately as misses.
        for chunk in chunks:
            assert self.manager.lookup([chunk], _CTX)[0] is LookupResult.MISS

        stats = self.manager.get_stats()
        assert stats is not None
        reduced = flatten_stats(stats)
        assert (
            reduced[
                histogram_count_key(
                    TieringOffloadingMetrics.LOOKUP_SYNC_DELAY, ("0:primary",)
                )
            ]
            == 2
        )
        assert (
            reduced[
                histogram_count_key(
                    TieringOffloadingMetrics.LOOKUP_SYNC_DELAY, ("1:example",)
                )
            ]
            == 2
        )
        assert (
            reduced[
                histogram_count_key(
                    TieringOffloadingMetrics.LOOKUP_SYNC_DELAY, ("2:example",)
                )
            ]
            == 2
        )
        assert not has_histogram_count(
            reduced, TieringOffloadingMetrics.LOOKUP_ASYNC_DELAY
        )

    def test_lookup_does_not_report_async_delay_for_promotion(self, manager_setup):
        """Promotion time is not included in lookup async delay."""
        self._start_request()
        chunk = to_keys(range(1))[0]
        self.secondary_tier1.chunks[chunk] = True

        # First lookup finds the chunk in a secondary tier; the commit
        # promotes it.
        assert self.manager.lookup([chunk], _CTX)[0] is LookupResult.HIT_PENDING
        assert self.manager.commit_hits([chunk], [16], _CTX) is not None

        # Promotion is not treated as unresolved secondary lookup time.
        self._simulate_on_schedule_end(new_req_ids=[_CTX.req_id])
        stats = self.manager.get_stats()
        assert stats is not None
        reduced = flatten_stats(stats)
        assert (
            reduced[
                histogram_count_key(
                    TieringOffloadingMetrics.LOOKUP_SYNC_DELAY, ("0:primary",)
                )
            ]
            == 1
        )
        assert (
            reduced[
                histogram_count_key(
                    TieringOffloadingMetrics.LOOKUP_SYNC_DELAY, ("1:example",)
                )
            ]
            == 1
        )
        assert not has_histogram_count(
            reduced, TieringOffloadingMetrics.LOOKUP_ASYNC_DELAY
        )

        # Promotion completes on the next scheduler step.
        self._simulate_on_schedule_end()

        # Next lookup resolves via the now-promoted primary-tier chunk.
        assert self.manager.lookup([chunk], _CTX)[0] is LookupResult.HIT

        stats = self.manager.get_stats()
        if stats is not None:
            assert not has_histogram_count(
                flatten_stats(stats), TieringOffloadingMetrics.LOOKUP_ASYNC_DELAY
            )

    def test_lookup_reports_async_delay_when_deferred_lookup_resolves(
        self, manager_setup, monkeypatch
    ):
        """Async delay is observed when a RETRY lookup later resolves."""
        ctx = ReqContext(req_id="req_lookup_finish")
        self._start_request(ctx)
        chunk = to_keys(range(1))[0]
        monkeypatch.setattr(
            self.secondary_tier1,
            "lookup",
            MagicMock(side_effect=[[LookupResult.RETRY], [LookupResult.HIT]]),
        )

        # First lookup is deferred by the secondary tier.
        assert self.manager.lookup([chunk], ctx)[0] is LookupResult.RETRY

        stats = self.manager.get_stats()
        if stats is not None:
            assert not has_histogram_count(
                flatten_stats(stats), TieringOffloadingMetrics.LOOKUP_ASYNC_DELAY
            )

        assert self.manager.lookup([chunk], ctx)[0] is LookupResult.HIT_PENDING

        stats = self.manager.get_stats()
        assert stats is not None
        reduced = flatten_stats(stats)
        assert (
            reduced[
                histogram_count_key(
                    TieringOffloadingMetrics.LOOKUP_SYNC_DELAY, ("1:example",)
                )
            ]
            == 1
        )
        assert (
            reduced[
                histogram_count_key(
                    TieringOffloadingMetrics.LOOKUP_ASYNC_DELAY, ("1:example",)
                )
            ]
            == 1
        )

    def test_partial_lookup(self, manager_setup):
        """Test lookup with partial hits."""
        chunks = to_keys(range(5))

        # Store first 3 chunks to primary
        self._start_request()
        self.manager.prepare_store(
            chunks[:3], [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        self.manager.complete_store(
            chunks[:3],
            [16, 32, 48],
            _CTX,
            trigger=StoreTrigger.ON_COMPUTE,
            success=True,
        )

        # Lookup all 5 chunks should return 3 (first 3 found)
        assert count_hits(self.manager, chunks) == 3

    def test_eviction_in_primary_tier(self, manager_setup):
        """Test eviction in primary tier when capacity is exceeded."""
        # Primary tier has capacity of 5 chunks
        # First, fill the primary tier
        chunks = to_keys(range(5))
        self._start_request()
        result = self.manager.prepare_store(
            chunks, positions_for(chunks), _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None
        assert len(result.keys_to_store) == 5
        self.manager.complete_store(
            chunks,
            positions_for(chunks),
            _CTX,
            trigger=StoreTrigger.ON_COMPUTE,
            success=True,
        )

        # End of step: release ref_cnt from cascade
        self._simulate_on_schedule_end()

        # Now try to store 2 more chunks (should trigger eviction)
        more_chunks = to_keys(range(5, 7))
        result = self.manager.prepare_store(
            more_chunks, [96, 112], _CTX, trigger=StoreTrigger.ON_COMPUTE
        )

        # Should evict 2 chunks from primary tier
        assert result is not None
        assert len(result.evicted_keys) == 2
        assert len(result.keys_to_store) == 2

    def test_partial_primary_store_cascades_each_resident_key_once(
        self, manager_setup, monkeypatch
    ):
        """Resident keys after the cut are retried, not cascaded, so that the
        retry, which offers them again, does not cascade them twice."""
        trigger = StoreTrigger.ON_COMPUTE
        self._start_request()
        self.manager.prepare_store(
            to_keys(range(3)), [16, 32, 48], _CTX, trigger=trigger
        )
        self.manager.complete_store(
            to_keys(range(3)), [16, 32, 48], _CTX, trigger=trigger
        )
        self._simulate_on_schedule_end()
        offer = to_keys([0, 3, 4, 5, 1, 2])
        positions = [16, 32, 48, 64, 80, 96]
        ctx = self._make_request_level_request(monkeypatch, "req_partial")

        # 2 free chunks, and the offered resident chunks are not evicted.
        result = self.manager.prepare_store(offer, positions, ctx, trigger=trigger)

        assert result is not None
        assert result.keys_to_store == to_keys([3, 4])
        assert result.keys_to_retry == to_keys([5, 1, 2])
        assert self._cascaded_keys_for("req_partial") == [set(to_keys([0]))]

        self.manager.complete_store(
            result.keys_to_store, positions[1:3], ctx, trigger=trigger
        )
        result = self.manager.prepare_store(
            to_keys([5, 1, 2]), positions[3:], ctx, trigger=trigger
        )

        assert result is not None
        assert result.keys_to_store == to_keys([5])
        assert not result.keys_to_retry
        cascaded = [k for keys in self._cascaded_keys_for("req_partial") for k in keys]
        assert sorted(cascaded) == sorted(to_keys([0, 1, 2, 3, 4]))

    def test_resumed_hit_does_not_repeat_pending_cascade(
        self, manager_setup, monkeypatch
    ):
        ctx = self._make_request_level_request(monkeypatch, "resumed")
        keys = to_keys([1])
        compute = StoreTrigger.ON_COMPUTE
        result = self.manager.prepare_store(keys, [16], ctx, trigger=compute)
        assert result is not None and result.keys_to_store == keys
        # The resumed GPU hit overlaps a retry of the original computed chunk.
        self.manager.prepare_store(keys, [16], ctx, trigger=StoreTrigger.ON_HIT)
        self.manager.complete_store(keys, [16], ctx, trigger=compute)
        self._simulate_on_schedule_end()
        assert self._cascaded_keys_for(ctx.req_id) == [set(keys)]

    def test_on_hit_store_cascades_to_request_level_tiers_only(
        self, manager_setup, monkeypatch
    ):
        """A hit's chunks were computed by an earlier request, so a tier that
        takes newly computed chunks must not be given them again."""
        resident, lost, computed = to_keys(range(3))
        trigger = StoreTrigger.ON_COMPUTE
        self._start_request()
        self.manager.prepare_store([resident], [16], _CTX, trigger=trigger)
        self.manager.complete_store([resident], [16], _CTX, trigger=trigger)
        self._simulate_on_schedule_end()
        ctx = self._make_request_level_request(monkeypatch, "req_hit")
        tier2_submit_store = MagicMock(wraps=self.secondary_tier2.submit_store)
        monkeypatch.setattr(self.secondary_tier2, "submit_store", tier2_submit_store)

        for keys, positions, trigger in (
            ([resident, lost], [16, 32], StoreTrigger.ON_HIT),
            ([computed], [48], StoreTrigger.ON_COMPUTE),
        ):
            result = self.manager.prepare_store(keys, positions, ctx, trigger=trigger)
            assert result is not None
            assert result.keys_to_store == keys[-1:]
            self.manager.complete_store(keys[-1:], positions[-1:], ctx, trigger=trigger)

        assert self._cascaded_keys_for("req_hit") == [{resident}, {lost}, {computed}]
        assert [set(c.args[0].keys) for c in tier2_submit_store.call_args_list] == [
            {computed}
        ]

    def test_request_order_survives_late_cascade_completion(self, manager_setup):
        """Cascade completion must not replace request order with I/O order."""
        chunks = to_keys(range(5))
        self._start_request()
        output = self.manager.prepare_store(
            chunks, positions_for(chunks), _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert output is not None
        self.manager.complete_store(
            chunks,
            positions_for(chunks),
            _CTX,
            trigger=StoreTrigger.ON_COMPUTE,
            success=True,
        )

        # Finalize while both secondary-tier cascades still pin primary chunks.
        self.manager.on_request_finished(_CTX)
        self._simulate_on_schedule_end()
        self._simulate_on_schedule_end()

        evict_ctx = ReqContext(req_id="evict")
        self._start_request(evict_ctx)
        output = self.manager.prepare_store(
            to_keys([5]), [16], evict_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        assert output is not None
        assert output.evicted_keys == [chunks[-1]]

    def test_late_old_store_submission_does_not_override_newer_request_order(
        self, manager_setup
    ):
        """Cascade submission after finish is not a new primary access."""
        old_blocks = to_keys(range(2))
        old_ctx = ReqContext(req_id="old")
        self._start_request(old_ctx)
        assert (
            self.manager.prepare_store(
                old_blocks, [16, 32], old_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        self.manager.on_request_finished(old_ctx)

        new_blocks = to_keys(range(2, 5))
        new_ctx = ReqContext(req_id="new")
        self._start_request(new_ctx)
        assert (
            self.manager.prepare_store(
                new_blocks, [16, 32, 48], new_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        self.manager.complete_store(
            new_blocks,
            [16, 32, 48],
            new_ctx,
            trigger=StoreTrigger.ON_COMPUTE,
            success=True,
        )
        self.manager.on_request_finished(new_ctx)

        # The old GPU->primary write lands after the newer request finished.
        # Its cascade pins must not turn it into the more recent request.
        self.manager.complete_store(
            old_blocks, [16, 32], old_ctx, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        self._simulate_on_schedule_end()
        self._simulate_on_schedule_end()

        evict_ctx = ReqContext(req_id="evict")
        self._start_request(evict_ctx)
        output = self.manager.prepare_store(
            to_keys([5]), [16], evict_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        assert output is not None
        assert output.evicted_keys == [old_blocks[-1]]

    def test_failed_store_no_cascade(self, manager_setup, monkeypatch):
        """Test that failed GPU→primary store doesn't cascade."""
        chunks = to_keys(range(3))

        tier1_submit_store = MagicMock(wraps=self.secondary_tier1.submit_store)
        tier2_submit_store = MagicMock(wraps=self.secondary_tier2.submit_store)
        monkeypatch.setattr(self.secondary_tier1, "submit_store", tier1_submit_store)
        monkeypatch.setattr(self.secondary_tier2, "submit_store", tier2_submit_store)

        # Prepare store
        self._start_request()
        result = self.manager.prepare_store(
            chunks, [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None

        # Complete store with failure — cascade must not happen
        self.manager.complete_store(
            chunks, [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=False
        )

        # submit_store was never called on either secondary tier
        tier1_submit_store.assert_not_called()
        tier2_submit_store.assert_not_called()

    def _hold_primary_chunks(self, count: int) -> set[int]:
        """Leave `count` stores in flight and reset_cache() to hold their slots."""
        flushed = to_keys(range(count))
        self._start_request()
        store = self.manager.prepare_store(
            flushed, positions_for(flushed), _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert store is not None and isinstance(store.store_spec, CPULoadStoreSpec)
        held_ids = set(store.store_spec.chunk_ids.tolist())
        assert len(held_ids) == count
        self.manager.reset_cache(flushed)
        return held_ids

    def test_reset_held_chunks_keep_promotions_off_held_slots(self, manager_setup):
        held_ids = self._hold_primary_chunks(4)
        secondary = to_keys([10, 11])
        for key in secondary:
            self.secondary_tier1.chunks[key] = True

        # Only 1 of 5 primary slots is unheld: 2 promotions are refused, 1 fits.
        assert self.manager.commit_hits(secondary, [16, 32], _CTX) is None
        assert self.manager.commit_hits(secondary[:1], [16], _CTX) is not None
        self._simulate_on_schedule_end()
        self._simulate_on_schedule_end()
        promoted_chunk = self.primary_tier._policy.get(secondary[0])
        assert promoted_chunk is not None and promoted_chunk.is_ready
        assert promoted_chunk.chunk_id not in held_ids

        # Once flushed, held slots return and both chunks promote.
        self.manager.on_reset_flushed()
        assert self.manager.commit_hits(secondary, [16, 32], _CTX) is not None
        self._simulate_on_schedule_end()
        self._simulate_on_schedule_end()
        assert self.manager.lookup(secondary, _CTX) == [
            LookupResult.HIT,
            LookupResult.HIT,
        ]

    def test_reset_holds_all_flushed_slots_until_flushed(self, manager_setup):
        self._hold_primary_chunks(self.primary_tier._num_chunks)
        secondary = to_keys([99])[0]
        self.secondary_tier1.chunks[secondary] = True

        assert self.manager.commit_hits([secondary], [16], _CTX) is None

        self.manager.on_reset_flushed()
        assert self.manager.commit_hits([secondary], [16], _CTX) is not None

    def test_commit_batches_submit_load_per_request(self, manager_setup, monkeypatch):
        """commit_hits() defers submit_load until on_schedule_end(), one per request.

        Chunks from different requests each get their own submit_load call, each
        carrying the correct req_context.
        """
        chunks = to_keys(range(4))
        for chunk in chunks:
            self.secondary_tier1.chunks[chunk] = True

        tier1_submit_load = MagicMock(wraps=self.secondary_tier1.submit_load)
        monkeypatch.setattr(self.secondary_tier1, "submit_load", tier1_submit_load)

        ctx_a = ReqContext(req_id="req_a")
        ctx_b = ReqContext(req_id="req_b")
        self._start_request(ctx_a)
        self._start_request(ctx_b)

        # Each request commits its secondary copies, which queues promotion.
        self._commit_promotion(chunks[:2], ctx_a)
        self._commit_promotion(chunks[2:], ctx_b)

        # submit_load must not fire during commit - only at end of step
        tier1_submit_load.assert_not_called()

        # simulate end of step
        self._simulate_on_schedule_end()

        assert tier1_submit_load.call_count == 2
        calls = tier1_submit_load.call_args_list
        jm_a = calls[0].args[0]
        jm_b = calls[1].args[0]
        assert set(jm_a.keys) == {chunks[0], chunks[1]}
        assert jm_a.req_context is ctx_a
        assert set(jm_b.keys) == {chunks[2], chunks[3]}
        assert jm_b.req_context is ctx_b

    def test_commit_shared_chunk_no_duplicate_promotion(
        self, manager_setup, monkeypatch
    ):
        """A chunk committed by two requests in the same step is promoted once.

        The first commit queues the promotion. The second sees it queued and
        waits on it, without triggering a second promotion.
        """
        shared_chunk = to_keys([0])[0]
        self.secondary_tier1.chunks[shared_chunk] = True

        tier1_submit_load = MagicMock(wraps=self.secondary_tier1.submit_load)
        monkeypatch.setattr(self.secondary_tier1, "submit_load", tier1_submit_load)

        ctx_a = ReqContext(req_id="req_a")
        ctx_b = ReqContext(req_id="req_b")
        self._start_request(ctx_a)
        self._start_request(ctx_b)

        result_a = self.manager.lookup([shared_chunk], ctx_a)[0]
        result_b = self.manager.lookup([shared_chunk], ctx_b)[0]

        # Both lookups find the shared_chunk on the secondary tier.
        assert result_a is LookupResult.HIT_PENDING
        assert result_b is LookupResult.HIT_PENDING
        assert self.manager.commit_hits([shared_chunk], [16], ctx_a) is not None
        # The second request sees the promotion queued.
        assert self.manager.lookup([shared_chunk], ctx_b)[0] is LookupResult.HIT_PENDING
        assert self.manager.commit_hits([shared_chunk], [16], ctx_b) is not None

        self._simulate_on_schedule_end()

        # Only one submit_load call despite two commits
        tier1_submit_load.assert_called_once()
        job_metadata = tier1_submit_load.call_args.args[0]
        assert list(job_metadata.keys) == [shared_chunk]
        assert job_metadata.req_context is ctx_a

    def test_commit_accepts_residents_when_remaining_slots_reset_held(
        self, manager_setup
    ):
        self._hold_primary_chunks(self.primary_tier._num_chunks - 1)
        resident, secondary = to_keys([45, 46])
        assert self.primary_tier.prepare_write([resident], {}, _CTX) is not None
        self.primary_tier.complete_write([resident], {}, _CTX, success=True)
        self.secondary_tier1.chunks[secondary] = True

        # Pinning resident consumes the only non-held slot; secondary cannot
        # promote alongside it while the rest are reset-held.
        sources = self.manager.commit_hits([resident], [16], _CTX).sources

        assert sources == {resident: CacheHitSource.HOST}
        assert resident in self.manager._req_state[_CTX.req_id].commit_pins
        assert self.manager.commit_hits([resident, secondary], [16, 32], _CTX) is None

    def test_recommit_repins_readable_keys(self, manager_setup):
        chunk = to_keys([47])[0]
        self._start_request()
        self.manager.prepare_store([chunk], [16], _CTX, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.complete_store(
            [chunk], [16], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        self._simulate_on_schedule_end()
        assert self.manager.commit_hits([chunk], [16], _CTX) is not None

        state = self.manager._req_state[_CTX.req_id]
        chunk_state = self.primary_tier._policy.get(chunk)
        assert chunk_state is not None
        assert state.commit_pins == {chunk}
        assert chunk_state.ref_cnt == 1

        # Not scheduled this step: the end-of-step hook releases the pins.
        self.manager.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=set()
            )
        )
        assert state.commit_pins == set()
        assert chunk in state.plan_sources
        assert chunk_state.ref_cnt == 0

        # A repeat commit re-pins the readable key.
        sources = self.manager.commit_hits([chunk], [16], _CTX).sources
        assert sources == {chunk: CacheHitSource.HOST}
        assert state.commit_pins == {chunk}
        assert chunk_state.ref_cnt == 1

    def test_on_schedule_end_keeps_pins_for_live_plans(self, manager_setup):
        chunk = to_keys([49])[0]
        self._start_request()
        self.manager.prepare_store([chunk], [16], _CTX, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.complete_store(
            [chunk], [16], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        self._simulate_on_schedule_end()
        assert self.manager.commit_hits([chunk], [16], _CTX) is not None
        state = self.manager._req_state[_CTX.req_id]

        self.manager.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=(),
                preempted_req_ids=(),
                live_plan_req_ids={_CTX.req_id},
            )
        )
        assert state.commit_pins == {chunk}

        self.manager.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=set()
            )
        )
        assert state.commit_pins == set()

    def test_finished_request_releases_its_commit_pins(self, manager_setup):
        """A plan that never reaches prepare_load (an aborted request, say)
        gives its commit pins back when the request finishes."""
        chunk = to_keys([50])[0]
        self._start_request()
        self.manager.prepare_store([chunk], [16], _CTX, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.complete_store(
            [chunk], [16], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        self._simulate_on_schedule_end()
        assert self.manager.commit_hits([chunk], [16], _CTX) is not None
        chunk_state = self.primary_tier._policy.get(chunk)
        assert chunk_state is not None
        assert chunk_state.ref_cnt == 1

        self.manager.on_request_finished(_CTX)

        assert chunk_state.ref_cnt == 0

    def _store_ready(self, keys: list[OffloadKey], ctx: ReqContext = _CTX) -> None:
        trigger = StoreTrigger.ON_COMPUTE
        positions = positions_for(keys)
        self.manager.prepare_store(keys, positions, ctx, trigger=trigger)
        self.manager.complete_store(keys, positions, ctx, trigger=trigger, success=True)

    def test_load_releases_every_commit_pin(self, manager_setup):
        """Commit, prepare_load and complete_load leave no reference behind:
        the load's own pin replaces the commit pin and is dropped at the end."""
        chunk = to_keys([60])[0]
        self._start_request()
        self._store_ready([chunk])
        chunk_state = self.primary_tier._policy.get(chunk)
        assert chunk_state is not None
        # Copies to the secondary tiers may still hold references of their own.
        base = chunk_state.ref_cnt

        assert self.manager.commit_hits([chunk], [16], _CTX) is not None
        assert chunk_state.ref_cnt == base + 1
        self.manager.prepare_load([chunk], [16], _CTX)
        assert chunk_state.ref_cnt == base + 1
        self.manager.complete_load([chunk], _CTX)

        assert chunk_state.ref_cnt == base
        assert not self.manager._req_state[_CTX.req_id].commit_pins

    def test_committed_chunk_survives_eviction_before_load(self, manager_setup):
        """Another request's stores fill the primary between the commit and
        prepare_load; they evict around the committed chunk, so the load still
        finds it."""
        chunk = to_keys([70])[0]
        self._start_request()
        self._store_ready([chunk])
        assert self.manager.commit_hits([chunk], [16], _CTX) is not None

        other = ReqContext(req_id="other")
        self._start_request(other)
        for key in to_keys(range(71, 76)):
            self._store_ready([key], other)

        assert self.primary_tier._policy.get(chunk) is not None
        self.manager.prepare_load([chunk], [16], _CTX)
        self.manager.complete_load([chunk], _CTX)

    def _write_primary(self, keys: list[OffloadKey], ctx: ReqContext = _CTX) -> None:
        """Make `keys` resident in the primary tier only, with no copies."""
        assert self.primary_tier.prepare_write(keys, {}, ctx) is not None
        self.primary_tier.complete_write(keys, {}, ctx, success=True)

    def test_promotion_does_not_evict_its_own_residents(self, manager_setup):
        """A promotion pins its plan's residents before it claims a slot, so
        the claim evicts another chunk instead."""
        residents = to_keys(range(80, 84))
        other, secondary = to_keys([84, 85])
        self._start_request()
        self._write_primary(residents)
        writer = ReqContext(req_id="writer")
        self._start_request(writer)
        self._write_primary([other], writer)
        # The five chunks fill the primary, so the claim must evict one.
        self.secondary_tier1.chunks[secondary] = True

        plan = [*residents, secondary]
        assert self.manager.commit_hits(plan, positions_for(plan), _CTX) is not None
        assert self.manager._req_state[_CTX.req_id].commit_pins == set()
        self._simulate_on_schedule_end()

        assert self.manager._req_state[_CTX.req_id].commit_pins == set(residents)
        assert all(
            result is LookupResult.HIT
            for result in self.primary_tier.lookup(residents, _CTX)
        )
        assert self.primary_tier.lookup([other], _CTX)[0] is LookupResult.MISS

    def test_failed_promotion_claim_releases_resident_pins(self, manager_setup):
        """A request's residents and its promotion slots are held together: a
        promotion that cannot claim a slot leaves its residents unpinned."""
        residents = to_keys(range(86, 90))
        secondary = to_keys([90])[0]
        self._start_request()
        self._write_primary(residents)
        writer = ReqContext(req_id="writer")
        self._start_request(writer)
        self.secondary_tier1.chunks[secondary] = True

        plan = [*residents, secondary]
        assert self.manager.commit_hits(plan, positions_for(plan), _CTX) is not None
        # A write after admission takes the free slot; only the residents
        # could make room.
        assert self.primary_tier.prepare_write(to_keys([91]), {}, writer) is not None
        self._simulate_on_schedule_end()
        assert self.manager._req_state[_CTX.req_id].commit_pins == set()
        for key in residents:
            chunk = self.primary_tier._policy.get(key)
            assert chunk is not None and chunk.ref_cnt == 0

        # The next step reads the failed claim back; the write still holds the slot.
        self._simulate_on_schedule_end()
        assert self.manager.commit_hits(plan, positions_for(plan), _CTX) is None

    def _lose_promotion_room(
        self, keys: list[OffloadKey], polled_tiers: Sequence[SecondaryTierManager] = ()
    ) -> list[OffloadKey]:
        """Commit `keys`, then fill the primary with a store before their
        promotions claim slots, those from `polled_tiers` before the step ends.
        Returns the stored chunks, evictable by then."""
        self._commit_promotion(keys)
        ctx = ReqContext(req_id=f"writer-{self.manager._next_job_id()}")
        self._start_request(ctx)
        stored = [make_offload_key(f"{ctx.req_id}-{i}".encode(), 0) for i in range(5)]
        positions, trigger = positions_for(stored), StoreTrigger.ON_PREEMPTION
        output = self.manager.prepare_store(stored, positions, ctx, trigger=trigger)
        assert output is not None and output.keys_to_store == stored
        self.manager._flush_pending_promotions([_CTX.req_id], tiers=polled_tiers)
        self._simulate_on_schedule_end()
        self.manager.complete_store(stored, positions, ctx, trigger=trigger)
        self._simulate_on_schedule_end()
        assert self.primary_tier.get_num_available_chunks() == 5
        return stored

    def _promotes(self, keys: list[OffloadKey]) -> bool:
        """Whether the request's next commit of `keys` promotes and lands them."""
        if self.manager.commit_hits(keys, positions_for(keys), _CTX) is None:
            return False
        self._simulate_on_schedule_end()
        committed = self.manager.commit_hits(keys, positions_for(keys), _CTX)
        assert committed is not None and committed.readable
        return True

    @pytest.mark.parametrize("num_tiers", [1, 2])
    @pytest.mark.parametrize("num_polled", [0, 1])
    def test_request_promotes_once_more_after_losing_its_room(
        self, manager_setup, num_tiers, num_polled
    ):
        """A store after the commit can take the room its promotions counted on.
        The next commit promotes again, also when the first one lost a job per
        tier, submitted together or not. After a second loss the request promotes
        no more."""
        keys = to_keys(range(4))
        tiers = [self.secondary_tier1, self.secondary_tier2][:num_tiers]
        for i, key in enumerate(keys):
            tiers[i % num_tiers].chunks[key] = True
        self._start_request()
        self._lose_promotion_room(keys, tiers[:num_polled])
        self._lose_promotion_room(keys, tiers[:num_polled])
        assert not self._promotes(keys)

    @pytest.mark.parametrize(
        "between", ["landed", "stored_by_others", "preempted", "reset", "primary_hit"]
    )
    def test_what_restores_the_extra_promotion(self, manager_setup, between):
        """A promotion that does not lose its room, a preemption or a cache reset
        makes the next loss a first one again. A commit of primary chunks does
        not."""
        keys, landed = to_keys(range(3)), to_keys(range(3, 5))
        for key in keys + landed:
            self.secondary_tier1.chunks[key] = True
        self._start_request()
        stored = self._lose_promotion_room(keys)
        if between == "landed":
            assert self._promotes(landed)
        elif between == "stored_by_others":
            # The promotion claims no slot, since another store wrote its keys.
            self._commit_promotion(landed)
            other = ReqContext(req_id="other")
            self._start_request(other)
            self._store_ready(landed, other)
            self._simulate_on_schedule_end()
        elif between == "primary_hit":
            committed = self.manager.commit_hits(stored[:1], [1], _CTX)
            assert committed is not None and committed.readable
        elif between == "reset":
            self.manager.reset_cache()
            self.manager.on_reset_flushed()
        self.manager.commit_hits((), (), _CTX)
        self._simulate_on_schedule_end(
            preempted_req_ids=(_CTX.req_id,) if between == "preempted" else ()
        )
        self._lose_promotion_room(keys)
        assert self._promotes(keys) == (between != "primary_hit")

    @pytest.mark.parametrize("between", ["other_promotion", "primary_hit"])
    def test_second_loss_counts_while_promotions_overlap(
        self, manager_setup, monkeypatch, between
    ):
        """Two promotions of a request are in flight and both lose their room, the
        later one first. Or a commit of primary chunks becomes readable before the
        retry loses. The request promotes no more in either case."""
        keys, other = to_keys(range(3)), to_keys(range(3, 5))
        for key in keys + other:
            self.secondary_tier1.chunks[key] = True
        self._start_request()
        stored = []
        if between == "primary_hit":
            stored = self._lose_promotion_room(keys)
        loads: list[TieringTransferJob] = []
        submit_load = self.secondary_tier1.submit_load
        with monkeypatch.context() as m:
            m.setattr(self.secondary_tier1, "submit_load", loads.append)
            for plan in [keys, other] if between == "other_promotion" else [keys]:
                self._commit_promotion(plan)
                self._simulate_on_schedule_end()
        if between == "primary_hit":
            committed = self.manager.commit_hits(stored[:1], [1], _CTX)
            assert committed is not None and committed.readable

        release = self._fill_primary(self.primary_tier.get_num_available_chunks())
        for job in reversed(loads):
            submit_load(job)
            self._simulate_on_schedule_end()
            assert not job.is_materialized()
        release()
        self.manager.commit_hits((), (), _CTX)
        assert not self._promotes(keys)

    @pytest.mark.parametrize("between", ["preempted", "reset"])
    def test_open_attempt_does_not_count_later(
        self, manager_setup, monkeypatch, between
    ):
        """One job of an attempt lost its room and the other one is still to come
        when the request is preempted or the cache is reset. The attempt counts no
        more, so the next loss is a first one again."""
        keys = to_keys(range(4))
        for key in keys[:3]:
            self.secondary_tier1.chunks[key] = True
        self.secondary_tier2.chunks[keys[3]] = True
        self._start_request()
        self._commit_promotion(keys)
        release = self._fill_primary(5)
        if between == "reset":
            self.manager._flush_pending_promotions(
                [_CTX.req_id], tiers=[self.secondary_tier1]
            )
            release()
            self.manager.reset_cache()
            self.manager.on_reset_flushed()
        else:
            loads: list[TransferJob] = []
            with monkeypatch.context() as m:
                m.setattr(self.secondary_tier2, "submit_load", loads.append)
                self._simulate_on_schedule_end(preempted_req_ids=(_CTX.req_id,))
            self.secondary_tier2.submit_load(*loads)
            self._simulate_on_schedule_end()
            release()
        self._lose_promotion_room(keys)
        assert self._promotes(keys)

    def _fill_primary(self, num_chunks: int) -> Callable[[], None]:
        """Write `num_chunks` primary chunks. Returns what gives them back."""
        keys, writer = to_keys(range(90, 90 + num_chunks)), ReqContext(req_id="writer")
        self._start_request(writer)
        assert self.primary_tier.prepare_write(keys, {}, writer)
        return partial(self.primary_tier.complete_write, keys, {}, writer, False)

    @pytest.mark.parametrize("second_job", ["on_time", "submitted_late", "claims_late"])
    def test_retry_that_loses_one_of_two_tiers_goes_on(
        self, manager_setup, monkeypatch, second_job
    ):
        """The retry has a job per tier, and the one that ends first loses its
        room. The other one gets its room, so the request promotes the rest."""
        keys = to_keys(range(4))
        for key in keys[:3]:
            self.secondary_tier1.chunks[key] = True
        self.secondary_tier2.chunks[keys[3]] = True
        self._start_request()
        self._lose_promotion_room(keys)

        loads: list[TransferJob] = []
        submit_load = self.secondary_tier2.submit_load
        with monkeypatch.context() as m:
            if second_job == "claims_late":
                m.setattr(self.secondary_tier2, "submit_load", loads.append)
            self._commit_promotion(keys)
            release = self._fill_primary(3)
            if second_job == "submitted_late":
                self.manager._flush_pending_promotions(
                    [_CTX.req_id], tiers=[self.secondary_tier1]
                )
                self.manager._process_finished_jobs()
            self._simulate_on_schedule_end()
        self._simulate_on_schedule_end()
        for job in loads:
            submit_load(job)
        release()
        assert self._promotes(keys)

    @pytest.mark.parametrize("is_dropped", [False, True])
    def test_late_loss_leaves_the_queued_retry(
        self, manager_setup, monkeypatch, is_dropped
    ):
        """The second job of an attempt loses its room when the retry is already
        queued, or was queued and dropped. That is still the first loss."""
        keys = to_keys(range(2))
        for tier, key in zip([self.secondary_tier1, self.secondary_tier2], keys):
            tier.chunks[key] = True
        self._start_request()
        loads: list[TransferJob] = []
        submit_load = self.secondary_tier2.submit_load
        with monkeypatch.context() as m:
            m.setattr(self.secondary_tier2, "submit_load", loads.append)
            self._lose_promotion_room(keys)

        self._commit_promotion(keys)
        if is_dropped:
            self.manager.commit_hits((), (), _CTX)
        release = self._fill_primary(5)
        submit_load(loads[0])
        self.manager._process_finished_jobs()
        release()
        assert self._promotes(keys)

    def test_losses_that_alternate_between_tiers_end_the_retries(
        self, manager_setup, monkeypatch
    ):
        """Each job loses its room while a job of the other tier is in flight, so
        two attempts always overlap. The request still promotes no more once two
        of them are lost."""
        keys = to_keys(range(2))
        claims: list[Callable[[], None]] = []
        self._start_request()
        with monkeypatch.context() as m:
            for tier, key in zip([self.secondary_tier1, self.secondary_tier2], keys):
                tier.chunks[key] = True
                submit_load = tier.submit_load
                m.setattr(
                    tier,
                    "submit_load",
                    lambda job, submit=submit_load: claims.append(partial(submit, job)),
                )
            for _ in range(3):
                self._commit_promotion(keys)
                self._simulate_on_schedule_end()
                release = self._fill_primary(5)
                claims.pop(0)()
                self._simulate_on_schedule_end()
                release()
        assert self.manager.commit_hits(keys, positions_for(keys), _CTX) is None

    def test_refused_commit_leaves_the_extra_promotion(self, manager_setup):
        """A commit that is refused for room promotes nothing, so the request may
        still promote the part that fits."""
        keys = to_keys(range(3))
        for key in keys:
            self.secondary_tier1.chunks[key] = True
        self._start_request()
        self._lose_promotion_room(keys)
        self._fill_primary(3)
        assert not self._promotes(keys)
        assert self._promotes(keys[:2])

    def test_commit_counts_the_residents_its_promotion_pins(self, manager_setup):
        """A promoting commit needs room for its evictable residents too, since
        its slot claim pins them before it allocates."""
        residents = to_keys(range(86, 90))
        secondary = to_keys([90])[0]
        self._start_request()
        self._write_primary(residents)
        writer = ReqContext(req_id="writer")
        self._start_request(writer)
        assert self.primary_tier.prepare_write(to_keys([91]), {}, writer) is not None
        self.secondary_tier1.chunks[secondary] = True

        plan = [*residents, secondary]
        assert self.manager.commit_hits(plan, positions_for(plan), _CTX) is None
        assert not self.manager._pending_load_submissions
        assert self.manager._req_state[_CTX.req_id].commit_pins == set()

    @pytest.mark.parametrize("submitted", [False, True])
    def test_commit_counts_other_plans_unpinned_residents(
        self, manager_setup, monkeypatch, submitted
    ):
        """A second promoting commit must count evictable residents of earlier
        plans whose promotions have not claimed primary slots yet (whether
        still queued or submitted but not materialized), so it does not
        over-commit the primary tier."""
        residents_a = to_keys(range(86, 89))
        residents_b = to_keys(range(89, 91))
        secondary_a, secondary_b = to_keys([91, 92])
        ctx_a = ReqContext(req_id="req-a")
        ctx_b = ReqContext(req_id="req-b")
        self._start_request(ctx_a)
        self._start_request(ctx_b)
        self._write_primary(residents_a, ctx_a)
        self._write_primary(residents_b, ctx_b)
        self.secondary_tier1.chunks[secondary_a] = True
        self.secondary_tier1.chunks[secondary_b] = True

        held_jobs: list[TransferJob] = []
        if submitted:
            monkeypatch.setattr(self.secondary_tier1, "submit_load", held_jobs.append)

        # Primary holds 5 chunks (3 + 2). Request A needs 3 residents + 1
        # promotion = 4 <= 5, leaving its residents unpinned until materialize.
        plan_a = [*residents_a, secondary_a]
        assert (
            self.manager.commit_hits(plan_a, positions_for(plan_a), ctx_a) is not None
        )
        if submitted:
            self._simulate_on_schedule_end()
            assert not self.manager._pending_load_submissions
            [job_meta] = self.manager._jobs.values()
            assert not job_meta.transfer_job.is_materialized()
        assert self.manager._req_state[ctx_a.req_id].commit_pins == set()

        # Request B needs 2 distinct residents + 1 promotion. Together A and B
        # would require 3 + 1 + 2 + 1 = 7 > 5 slots, so B must not be admitted.
        plan_b = [*residents_b, secondary_b]
        assert self.manager.commit_hits(plan_b, positions_for(plan_b), ctx_b) is None
        assert self.manager._req_state[ctx_b.req_id].commit_pins == set()
        assert secondary_b not in self.manager._inflight_promotion_keys

        # Sharing A's residents does not double-count them: 3 shared residents
        # + 2 promotions (secondary_a, secondary_b) = 5 <= 5 fits.
        shared_plan_b = [*residents_a, secondary_b]
        assert (
            self.manager.commit_hits(shared_plan_b, positions_for(shared_plan_b), ctx_b)
            is not None
        )
        self._simulate_on_schedule_end()
        if submitted:
            assert len(held_jobs) == 2
            for job in held_jobs:
                assert job.materialize()
        assert self.manager._req_state[ctx_a.req_id].commit_pins == set(residents_a)
        assert self.manager._req_state[ctx_b.req_id].commit_pins == set(residents_a)
        for key in residents_a:
            assert self.primary_tier.lookup([key], ctx_a)[0] is LookupResult.HIT

    def test_admit_ignores_unscheduled_host_plan_residents(self, manager_setup):
        """Guards against over-counting (passes without the fix): an
        unscheduled pure-HOST plan whose pins were released at step end has no
        pending promotion, so another request promoting a shared key must not
        count its stale residents."""
        host_only = to_keys(range(100, 103))
        shared, extra1, extra2 = to_keys([103, 104, 105])
        evictor = to_keys([106, 107])
        ctx_u = ReqContext(req_id="req-unscheduled")
        ctx_a = ReqContext(req_id="req-a")
        ctx_b = ReqContext(req_id="req-b")
        for ctx in (ctx_u, ctx_a, ctx_b):
            self._start_request(ctx)
        self._write_primary([shared, *host_only], ctx_u)
        self.secondary_tier1.chunks[shared] = True
        self.secondary_tier1.chunks[extra1] = True
        self.secondary_tier1.chunks[extra2] = True

        # Unscheduled pure-HOST plan keeps plan_sources after step end drops pins.
        plan_u = [shared, *host_only]
        assert (
            self.manager.commit_hits(plan_u, positions_for(plan_u), ctx_u) is not None
        )
        self.manager.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=set()
            )
        )
        assert self.manager._req_state[ctx_u.req_id].commit_pins == set()

        # Evict `shared` from primary so req_a promotes it; host_only stays in
        # primary (3 evictable chunks) alongside the 2 evictor chunks.
        self._write_primary(evictor, ctx_a)
        assert self.primary_tier.lookup([shared], ctx_a)[0] is LookupResult.MISS
        assert self.manager.commit_hits([shared], [16], ctx_a) is not None

        # Primary has 5 available chunks; req_a needs 1 (shared) and req_b needs
        # 2 (extra1, extra2) = 3 <= 5. Stale host_only (3 chunks) belongs to
        # ctx_u, which has no pending promotion; counting it would make 6 > 5.
        assert self.manager.commit_hits([extra1, extra2], [16, 32], ctx_b) is not None

    def test_superseded_promotion_keeps_the_new_plans_pins(
        self, manager_setup, monkeypatch
    ):
        """A promotion submitted for an earlier plan that cannot claim a slot
        leaves the request's current plan pinned."""
        resident, secondary = to_keys([92, 93])
        self._start_request()
        self._write_primary([resident])
        self.secondary_tier1.chunks[secondary] = True
        held_jobs: list[TransferJob] = []
        monkeypatch.setattr(self.secondary_tier1, "submit_load", held_jobs.append)

        assert (
            self.manager.commit_hits([resident, secondary], [16, 32], _CTX) is not None
        )
        self._simulate_on_schedule_end()
        [job] = held_jobs
        # The next plan reads only the resident, so it pins it now.
        assert self.manager.commit_hits([resident], [16], _CTX) is not None
        state = self.manager._req_state[_CTX.req_id]
        assert state.commit_pins == {resident}

        writer = ReqContext(req_id="writer")
        self._start_request(writer)
        assert self.primary_tier.prepare_write(to_keys(range(94, 98)), {}, writer)
        assert not job.materialize()
        assert state.commit_pins == {resident}

    def test_unscheduled_plan_keeps_pins_while_promoting(self, manager_setup):
        """A plan's promotion pins its residents as it claims its slot, and the
        unscheduled plan keeps them while the promotion is in flight, so they
        are not evicted and re-promoted every step."""
        resident, secondary = to_keys([42, 43])
        self._start_request()
        assert self.primary_tier.prepare_write([resident], {}, _CTX) is not None
        self.primary_tier.complete_write([resident], {}, _CTX, success=True)
        self.secondary_tier1.chunks[secondary] = True
        # The walk finds the secondary copy; the commit promotes it and
        # reserves both.
        assert self.manager.lookup([secondary], _CTX)[0] is LookupResult.HIT_PENDING
        assert (
            self.manager.commit_hits([resident, secondary], [16, 32], _CTX) is not None
        )
        state = self.manager._req_state[_CTX.req_id]
        assert state.commit_pins == set()

        self.manager.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=set()
            )
        )
        assert state.commit_pins == {resident}

        # Once the promotion lands and nothing is queued or in flight, the
        # pins go as usual.
        self._simulate_on_schedule_end()
        self._simulate_on_schedule_end()
        assert self.primary_tier.lookup([secondary], _CTX)[0] is LookupResult.HIT
        self.manager.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=set()
            )
        )
        assert state.commit_pins == set()

    def test_unscheduled_plan_keeps_pins_while_another_store_lands(self, manager_setup):
        """A plan waiting on a chunk another request is still writing keeps
        its other pins, and gives them back once nothing it needs is pending."""
        resident, in_flight = to_keys([44, 45])
        self._start_request()
        assert self.primary_tier.prepare_write([resident], {}, _CTX) is not None
        self.primary_tier.complete_write([resident], {}, _CTX, success=True)
        writer = ReqContext(req_id="writer")
        self._start_request(writer)
        trigger = StoreTrigger.ON_COMPUTE
        assert (
            self.manager.prepare_store([in_flight], [16], writer, trigger=trigger)
            is not None
        )
        assert (
            self.manager.commit_hits([resident, in_flight], [16, 32], _CTX) is not None
        )
        state = self.manager._req_state[_CTX.req_id]
        assert state.commit_pins == {resident}
        not_live = ScheduleEndContext(
            new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=set()
        )

        self.manager.on_schedule_end(not_live)
        assert state.commit_pins == {resident}

        # The landing pins the key for the waiting plan; with nothing left
        # pending, the unscheduled plan gives its pins back.
        self.manager.complete_store([in_flight], [16], writer, trigger=trigger)
        assert state.commit_pins == {resident, in_flight}
        self.manager.on_schedule_end(not_live)
        assert state.commit_pins == set()

    def test_unscheduled_plan_keeps_pin_when_its_promotion_skips_the_key(
        self, manager_setup
    ):
        """Another request's store takes the slot of a key whose promotion a
        plan committed, so the promotion skips the key, and the store's landing
        pins it for the plan. The key stays in the plan, so the unscheduled
        plan keeps that pin while its other key is still being written."""
        promoted, in_flight = to_keys([60, 61])
        self.secondary_tier1.chunks[promoted] = True
        writer, other = ReqContext(req_id="writer"), ReqContext(req_id="other")
        for req_context in (writer, other, _CTX):
            self._start_request(req_context)
        trigger = StoreTrigger.ON_COMPUTE
        not_live = ScheduleEndContext(
            new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=set()
        )

        assert (
            self.manager.prepare_store([in_flight], [32], writer, trigger=trigger)
            is not None
        )
        assert self.manager.lookup([promoted], _CTX)[0] is LookupResult.HIT_PENDING
        assert self.manager.commit_hits([promoted, in_flight], [16, 32], _CTX)
        assert (
            self.manager.prepare_store([promoted], [16], other, trigger=trigger)
            is not None
        )
        # The step end submits the promotion, which finds the key's slot taken.
        self.manager.on_schedule_end(not_live)
        self.manager.complete_store([promoted], [16], other, trigger=trigger)
        state = self.manager._req_state[_CTX.req_id]
        assert state.commit_pins == {promoted}

        # The next step's first lookup reaps the promotion.
        assert self.manager.lookup([promoted], other)[0] is LookupResult.HIT
        assert state.commit_pins <= state.plan_sources.keys()
        self.manager.on_schedule_end(not_live)
        assert state.commit_pins == {promoted}
        assert self.primary_tier.is_evictable(promoted) is False

        # Once the write lands nothing is pending, and the pins go.
        self.manager.complete_store([in_flight], [32], writer, trigger=trigger)
        self.manager.on_schedule_end(not_live)
        assert state.commit_pins == set()

    def test_unscheduled_plan_waits_for_skipped_key_after_its_promotion_ends(
        self, manager_setup
    ):
        """The promotion that skipped a key ends before the other request's
        store of it lands. The plan still waits for that store, so its resident
        key stays pinned until the store lands."""
        promoted, resident = to_keys([62, 63])
        self.secondary_tier1.chunks[promoted] = True
        other = ReqContext(req_id="other")
        for req_context in (other, _CTX):
            self._start_request(req_context)
        assert self.primary_tier.prepare_write([resident], {}, _CTX) is not None
        self.primary_tier.complete_write([resident], {}, _CTX, success=True)
        trigger = StoreTrigger.ON_COMPUTE
        not_live = ScheduleEndContext(
            new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=set()
        )

        assert self.manager.lookup([promoted], _CTX)[0] is LookupResult.HIT_PENDING
        assert self.manager.commit_hits([promoted, resident], [16, 32], _CTX)
        assert (
            self.manager.prepare_store([promoted], [16], other, trigger=trigger)
            is not None
        )
        # The step end submits the promotion, which finds the key's slot taken.
        self.manager.on_schedule_end(not_live)
        # The next step's first lookup reaps it, with the store still running.
        assert self.manager.lookup([promoted], other)[0] is LookupResult.HIT_PENDING
        state = self.manager._req_state[_CTX.req_id]
        self.manager.on_schedule_end(not_live)
        assert state.commit_pins == {resident}

        # The landing pins the key too; then nothing is pending, and the pins go.
        self.manager.complete_store([promoted], [16], other, trigger=trigger)
        assert state.commit_pins == {promoted, resident}
        self.manager.on_schedule_end(not_live)
        assert state.commit_pins == set()

    def test_unscheduled_plan_releases_relanded_pin_with_nothing_pending(
        self, manager_setup
    ):
        """A key of a waiting plan is evicted and lands again, which pins it
        for the plan. With its other keys resident or gone and none in flight,
        the unscheduled plan gives that pin back at the end of the step."""
        relanded, gone, resident = to_keys([46, 47, 48])
        filler = to_keys(range(49, 53))
        self._start_request()

        def write(keys: list[OffloadKey]) -> None:
            assert self.primary_tier.prepare_write(keys, {}, _CTX) is not None
            self.primary_tier.complete_write(keys, {}, _CTX, success=True)

        write([relanded, gone, *filler[:2]])
        write([resident])
        assert (
            self.manager.commit_hits([relanded, gone, resident], [16, 32, 48], _CTX)
            is not None
        )
        state = self.manager._req_state[_CTX.req_id]
        not_live = ScheduleEndContext(
            new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=set()
        )
        self.manager.on_schedule_end(not_live)
        assert state.commit_pins == set()

        write(filler[2:])
        for key, result in (
            (relanded, LookupResult.MISS),
            (gone, LookupResult.MISS),
            (resident, LookupResult.HIT),
        ):
            assert self.primary_tier.lookup([key], _CTX)[0] is result

        writer = ReqContext(req_id="writer")
        self._start_request(writer)
        trigger = StoreTrigger.ON_COMPUTE
        assert self.manager.prepare_store([relanded], [16], writer, trigger=trigger)
        self.manager.complete_store([relanded], [16], writer, trigger=trigger)
        assert state.commit_pins == {relanded}
        assert self.primary_tier.lookup([resident], _CTX)[0] is LookupResult.HIT

        self.manager.on_schedule_end(not_live)
        assert state.commit_pins == set()

    def test_lookup_of_secondary_copy_queues_nothing(self, manager_setup, monkeypatch):
        """lookup() only discovers: a copy held only by a secondary tier is
        reported HIT_PENDING, but nothing is promoted or allocated, so a
        request that never commits takes no primary space."""
        promoted = to_keys(range(80, 85))
        new_keys = to_keys(range(85, 90))
        for key in promoted:
            self.secondary_tier1.chunks[key] = True
        tier1_submit_load = MagicMock(wraps=self.secondary_tier1.submit_load)
        monkeypatch.setattr(self.secondary_tier1, "submit_load", tier1_submit_load)

        r1, r2 = ReqContext(req_id="r1"), ReqContext(req_id="r2")
        self._start_request(r1)
        self._start_request(r2)
        for key in promoted:
            assert self.manager.lookup([key], r1)[0] is LookupResult.HIT_PENDING
        assert not self.manager._pending_load_submissions
        assert not self.manager._inflight_promotion_keys
        self._simulate_on_schedule_end()
        self._simulate_on_schedule_end()
        tier1_submit_load.assert_not_called()

        # The whole primary is still free for another request's stores.
        out = self.manager.prepare_store(
            new_keys, positions_for(new_keys), r2, trigger=StoreTrigger.ON_COMPUTE
        )
        assert out is not None
        assert out.keys_to_store == new_keys
        assert out.evicted_keys == []
        assert self.manager._req_state[r1.req_id].plan_sources == {}

    def test_committed_promotion_is_pinned_when_it_lands(
        self, manager_setup, monkeypatch
    ):
        """commit_hits() queues promotions on two tiers and records each
        tier's provenance; the chunk that lands first is pinned for the plan,
        and the pin survives on_schedule_end() while the second is in
        flight."""
        k1, k2 = to_keys([86, 87])
        monkeypatch.setattr(
            self.secondary_tier1, "cache_hit_source", CacheHitSource.DISK
        )
        monkeypatch.setattr(
            self.secondary_tier2, "cache_hit_source", CacheHitSource.P2P
        )
        self.secondary_tier1.chunks[k1] = True
        self.secondary_tier2.chunks[k2] = True

        # Hold tier2's promotion open so k2 stays in flight after k1 lands.
        held_jobs = []
        monkeypatch.setattr(
            self.secondary_tier2, "submit_load", lambda job: held_jobs.append(job)
        )

        self._start_request()
        assert self.manager.lookup([k1], _CTX)[0] is LookupResult.HIT_PENDING
        assert self.manager.lookup([k2], _CTX)[0] is LookupResult.HIT_PENDING
        assert not self.manager._inflight_promotion_keys

        sources = self.manager.commit_hits([k1, k2], [16, 32], _CTX).sources
        assert sources == {
            k1: CacheHitSource.DISK,
            k2: CacheHitSource.P2P,
        }
        assert self.manager._inflight_promotion_keys == {k1, k2}
        state = self.manager._req_state[_CTX.req_id]
        assert state.commit_pins == set()

        self._simulate_on_schedule_end()  # flush both promotions
        self._simulate_on_schedule_end()  # settle tier1 completion

        k1_chunk = self.primary_tier._policy.get(k1)
        assert k1_chunk is not None
        assert len(held_jobs) == 1
        # k1 landed and is pinned; k2 is still in flight, so the unscheduled
        # plan keeps the pin.
        assert state.commit_pins == {k1}
        assert k1_chunk.ref_cnt == 1

    def test_recommit_adopts_new_promotion_source_after_eviction(
        self, manager_setup, monkeypatch
    ):
        """If an unscheduled plan's HOST chunk is evicted and later re-promoted
        from a secondary tier, re-committing reports the new secondary source."""
        chunk = to_keys([88])[0]
        monkeypatch.setattr(
            self.secondary_tier1, "cache_hit_source", CacheHitSource.DISK
        )
        self._start_request()
        self._store_ready([chunk])
        self._simulate_on_schedule_end()
        assert self.manager.commit_hits([chunk], [16], _CTX).sources == {
            chunk: CacheHitSource.HOST
        }

        # Unscheduled: drops commit pins while keeping plan_sources[chunk]=HOST.
        self._simulate_on_schedule_end()
        # Evict chunk from primary while secondary_tier1 still holds it.
        other = ReqContext(req_id="other")
        self._start_request(other)
        for key in to_keys(range(89, 94)):
            self._store_ready([key], other)
        assert self.primary_tier.lookup([chunk], _CTX)[0] is LookupResult.MISS
        self.secondary_tier1.chunks[chunk] = True

        # Re-commit promotes from tier1: source updates from HOST to DISK.
        assert self.manager.lookup([chunk], _CTX)[0] is LookupResult.HIT_PENDING
        assert self.manager.commit_hits([chunk], [16], _CTX).sources == {
            chunk: CacheHitSource.DISK
        }

    def test_peer_lookup_and_claim_hits_do_not_leak_commit_pin(self, manager_setup):
        """A secondary tier serving an external peer via parent.lookup() and
        parent.claim_hits() never calls commit_hits() or prepare_load(), so
        completing the peer read must return ref_cnt to 0 without a step."""
        from vllm.v1.kv_offload.tiering.base import JobResult

        k1 = to_keys([95])[0]
        self.secondary_tier1.chunks[k1] = True
        parent = self.manager._tier_parents[self.secondary_tier2]
        peer = ReqContext(req_id="peer-1")

        parent.on_new_request(peer)
        assert parent.lookup([k1], peer)[0] is LookupResult.HIT_PENDING
        # The serve's claim, not its lookup, promotes the tier1 copy.
        assert parent.claim_hits([k1], peer).pending_keys == [k1]
        self._simulate_on_schedule_end()  # submit promotion from tier1

        claim = parent.claim_hits([k1], peer, promote=False)
        assert claim.job is not None
        assert list(claim.job.keys) == [k1]
        k1_chunk = self.primary_tier._policy.get(k1)
        assert k1_chunk is not None
        # Only claim_hits' read pin is held (no extra commit pin).
        assert k1_chunk.ref_cnt == 1
        assert self.manager._req_state[peer.req_id].commit_pins == set()

        # Completing the claim job returns ref_cnt to 0 immediately (idle engine).
        self.secondary_tier2.completed_jobs.append(
            JobResult(job_id=claim.job.job_id, success=True)
        )
        self.manager._process_finished_jobs()
        assert k1_chunk.ref_cnt == 0
        assert not self.manager._jobs

    def test_claim_serves_residents_when_remaining_slots_reset_held(
        self, manager_setup
    ):
        self._hold_primary_chunks(self.primary_tier._num_chunks - 1)
        resident, secondary = to_keys([40, 41])
        assert self.primary_tier.prepare_write([resident], {}, _CTX) is not None
        self.primary_tier.complete_write([resident], {}, _CTX, success=True)
        # _claim excludes tier_idx=0; place the secondary-only key on tier 2.
        self.secondary_tier2.chunks[secondary] = True

        claim = self.manager._claim(
            [resident, secondary], {}, _CTX, 0, kind=JobKind.SERVE
        )

        assert claim.job is not None
        assert list(claim.job.keys) == [resident]
        assert claim.rejected_keys == [secondary]
        resident_chunk = self.primary_tier._policy.get(resident)
        assert resident_chunk is not None
        assert resident_chunk.ref_cnt == 1

    def test_claim_retries_promotion_without_double_queueing(
        self, manager_setup, monkeypatch
    ):
        """A claim queues a promotion without allocating; claiming the key again
        while it is queued neither queues nor allocates it twice."""
        chunk = to_keys([42])[0]
        self._start_request()
        # _claim excludes the claiming tier; use the second secondary tier.
        self.secondary_tier2.chunks[chunk] = True
        prepare_write = MagicMock(wraps=self.primary_tier.prepare_write)
        monkeypatch.setattr(self.primary_tier, "prepare_write", prepare_write)

        first = self.manager._claim([chunk], {}, _CTX, 0, kind=JobKind.SERVE)
        second = self.manager._claim([chunk], {}, _CTX, 0, kind=JobKind.SERVE)

        assert first.pending_keys == [chunk]
        assert second.pending_keys == [chunk]
        prepare_write.assert_not_called()
        [pending] = self.manager._pending_load_submissions.values()
        assert pending[_CTX.req_id].keys == [chunk]

    def test_claim_rejects_promotions_beyond_the_primary_space(self, manager_setup):
        """With room for one more chunk, the claim queues the first promotion
        and rejects the second."""
        first, second = to_keys([44, 45])
        self._start_request()
        self.secondary_tier2.chunks[first] = True
        self.secondary_tier2.chunks[second] = True
        # Leave one free primary chunk; in-flight writes cannot be evicted.
        for key in to_keys(range(70, 74)):
            assert self.primary_tier.prepare_write([key], {}, _CTX) is not None

        claim = self.manager._claim([first, second], {}, _CTX, 0, kind=JobKind.SERVE)

        assert claim.pending_keys == [first]
        assert claim.rejected_keys == [second]

    def test_claim_counts_pending_plan_residents_once(self, manager_setup, monkeypatch):
        """A multi-key claim counts other plans' unpinned residents once per
        claim rather than rescanning per promoted key."""
        residents_a = to_keys(range(86, 89))
        secondary_a, first, second = to_keys([91, 92, 93])
        ctx_a = ReqContext(req_id="req-a")
        ctx_b = ReqContext(req_id="req-b")
        self._start_request(ctx_a)
        self._start_request(ctx_b)
        self._write_primary(residents_a, ctx_a)
        self.secondary_tier1.chunks[secondary_a] = True
        self.secondary_tier2.chunks[first] = True
        self.secondary_tier2.chunks[second] = True

        # Request A reserves 3 unpinned residents + 1 promotion = 4/5 chunks,
        # leaving room for only one promoted key in B's claim.
        plan_a = [*residents_a, secondary_a]
        assert (
            self.manager.commit_hits(plan_a, positions_for(plan_a), ctx_a) is not None
        )
        count_residents = MagicMock(
            wraps=self.manager._count_pending_evictable_residents
        )
        monkeypatch.setattr(
            self.manager, "_count_pending_evictable_residents", count_residents
        )

        claim = self.manager._claim([first, second], {}, ctx_b, 0, kind=JobKind.SERVE)

        assert claim.pending_keys == [first]
        assert claim.rejected_keys == [second]
        assert count_residents.call_count == 1

    def test_claim_does_not_repromote_for_a_failed_request(
        self, manager_setup, monkeypatch
    ):
        """A request whose promotion could not claim primary space gets no more
        promotions, from a claim either."""
        from vllm.v1.kv_offload.tiering.base import JobResult

        chunk = to_keys([44])[0]
        # _claim excludes the claiming tier; use the second secondary tier.
        self.secondary_tier2.chunks[chunk] = True
        self._start_request()

        def submit_failing(job_metadata):
            self.secondary_tier2.completed_jobs.append(
                JobResult(job_id=job_metadata.job_id, success=False)
            )

        monkeypatch.setattr(self.secondary_tier2, "submit_load", submit_failing)
        self._commit_promotion([chunk])
        self._simulate_on_schedule_end()
        self._simulate_on_schedule_end()
        assert self.primary_tier.lookup([chunk], _CTX)[0] is LookupResult.MISS

        claim = self.manager._claim([chunk], {}, _CTX, 0, kind=JobKind.SERVE)

        assert claim.rejected_keys == [chunk]

    def test_commit_is_readable_once_every_key_is_pinned(self, manager_setup):
        """A commit that queues a promotion is pending; committing the same
        keys after the promotion lands reports them readable."""
        resident, secondary = to_keys([70, 71])
        self.secondary_tier1.chunks[secondary] = True
        self._start_request()
        self._store_ready([resident])

        pending = self.manager.commit_hits([resident, secondary], [16, 32], _CTX)
        assert pending is not None and not pending.readable
        self._simulate_on_schedule_end()
        self.manager._process_finished_jobs()

        committed = self.manager.commit_hits([resident, secondary], [16, 32], _CTX)
        assert committed is not None and committed.readable

    def test_commit_refuses_a_failed_request(self, manager_setup):
        """A request whose promotion could not claim primary space sees its
        secondary-only keys MISS, and a commit that needs a promotion is
        refused without queuing one."""
        chunk, resident = to_keys([46, 47])
        self.secondary_tier1.chunks[chunk] = True
        self._start_request()
        self._store_ready([resident])
        self.manager._promotion_failed_requests.add(_CTX.req_id)

        assert self.manager.lookup([chunk], _CTX)[0] is LookupResult.MISS
        assert self.manager.commit_hits([resident, chunk], [16, 32], _CTX) is None
        assert not self.manager._pending_load_submissions
        assert self.manager._req_state[_CTX.req_id].commit_pins == set()
        # Residents need no promotion and still commit.
        assert self.manager.commit_hits([resident], [16], _CTX).sources == {
            resident: CacheHitSource.HOST
        }

    def test_failed_request_can_wait_on_a_shared_promotion(self, manager_setup):
        """A failed request can still use a promotion another request started."""
        key = to_keys([0])[0]
        residents = to_keys(range(1, 6))
        reader = ReqContext(req_id="reader")
        other = ReqContext(req_id="other")
        self._start_request()
        self._start_request(reader)
        self._start_request(other)
        self._write_primary(residents, reader)
        self.secondary_tier1.chunks[key] = True

        # Twice, a concurrent load takes all five slots before the promotion
        # claims one. After the second loss the request promotes no more.
        positions = positions_for(residents)
        for _ in range(2):
            self._commit_promotion([key])
            assert self.manager.commit_hits(residents, positions, reader) is not None
            self.manager.prepare_load(residents, positions, reader)
            self._simulate_on_schedule_end()
            self.manager.complete_load(residents, reader)
        assert self.manager.lookup([key], _CTX)[0] is LookupResult.MISS

        self._commit_promotion([key], other)
        assert self.manager.lookup([key], _CTX)[0] is LookupResult.HIT_PENDING
        pending = self.manager.commit_hits([key], [16], _CTX)
        assert pending is not None and not pending.readable
        self._simulate_on_schedule_end()
        ready = self.manager.commit_hits([key], [16], _CTX)
        assert ready is not None and ready.readable

    def test_recommit_after_failed_promotion_reports_requeued_key(self, manager_setup):
        key = to_keys([0])[0]
        residents = to_keys(range(1, 6))
        reader = ReqContext(req_id="reader")
        other = ReqContext(req_id="other")
        self._start_request()
        self._start_request(reader)
        self._start_request(other)
        self._write_primary(residents, reader)
        self.secondary_tier1.chunks[key] = True

        self._commit_promotion([key])
        waiting = self.manager.commit_hits([key], [16], _CTX)
        assert waiting is not None and not waiting.readable
        positions = positions_for(residents)
        assert self.manager.commit_hits(residents, positions, reader) is not None
        self.manager.prepare_load(residents, positions, reader)
        self._simulate_on_schedule_end()
        self.manager.complete_load(residents, reader)

        self._commit_promotion([key], other)
        pending = self.manager.commit_hits([key], [16], _CTX)
        assert pending is not None and list(pending.sources) == [key]

    def test_commit_promotes_all_or_nothing(self, manager_setup):
        """When the primary tier cannot fit every promotion a commit needs,
        the commit is refused whole: nothing is queued and nothing is pinned,
        and a smaller commit can still use the room."""
        resident = to_keys([50])[0]
        secondary = to_keys(range(51, 55))
        for key in secondary:
            self.secondary_tier1.chunks[key] = True
        self._start_request()
        self._store_ready([resident])
        # Leave three chunks that a promotion can take; in-flight writes
        # cannot be evicted.
        other = ReqContext(req_id="other")
        self._start_request(other)
        assert self.primary_tier.prepare_write(to_keys([60]), {}, other) is not None

        assert self.manager.lookup([resident], _CTX)[0] is LookupResult.HIT
        assert (
            self.manager.commit_hits([resident, *secondary], [16, 32, 48, 64, 80], _CTX)
            is None
        )
        assert not self.manager._pending_load_submissions
        assert not self.manager._inflight_promotion_keys
        assert self.manager._req_state[_CTX.req_id].commit_pins == set()

        sources = self.manager.commit_hits(
            [resident, *secondary[:3]], [16, 32, 48, 64], _CTX
        )
        assert sources is not None
        assert set(self.manager._inflight_promotion_keys) == set(secondary[:3])

    def test_complete_store_forwards_req_context_to_submit_store(
        self, manager_setup, monkeypatch
    ):
        """complete_store cascades to secondary tiers with the correct req_context."""
        chunks = to_keys(range(2))

        tier1_submit_store = MagicMock(wraps=self.secondary_tier1.submit_store)
        monkeypatch.setattr(self.secondary_tier1, "submit_store", tier1_submit_store)

        ctx = ReqContext(req_id="req_ctx", kv_transfer_params={"key": "value"})

        self._start_request(ctx)
        self.manager.prepare_store(
            chunks, [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        self.manager.complete_store(
            chunks, [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE, success=True
        )

        assert tier1_submit_store.call_count == 1
        job_metadata = tier1_submit_store.call_args.args[0]
        assert job_metadata.req_context is ctx

    def test_on_request_finished_delays_only_secondary_until_store_submitted(
        self, manager_setup, monkeypatch
    ):
        """Primary order commits immediately; secondary cleanup waits."""
        chunks = to_keys(range(2))
        ctx = ReqContext(req_id="req_delayed_secondary")
        calls: list[tuple[str, str]] = []

        monkeypatch.setattr(
            self.primary_tier,
            "on_request_finished",
            MagicMock(
                side_effect=lambda req_context: calls.append(
                    ("primary_finish", req_context.req_id)
                )
            ),
        )

        original_submit_store1 = self.secondary_tier1.submit_store
        original_submit_store2 = self.secondary_tier2.submit_store

        def submit_store1(job_metadata):
            calls.append(("submit_store_1", job_metadata.req_context.req_id))
            return original_submit_store1(job_metadata)

        def submit_store2(job_metadata):
            calls.append(("submit_store_2", job_metadata.req_context.req_id))
            return original_submit_store2(job_metadata)

        tier1_on_request_finished = MagicMock(
            side_effect=lambda req_context: calls.append(
                ("secondary_finish_1", req_context.req_id)
            )
        )
        tier2_on_request_finished = MagicMock(
            side_effect=lambda req_context: calls.append(
                ("secondary_finish_2", req_context.req_id)
            )
        )
        monkeypatch.setattr(
            self.secondary_tier1, "submit_store", MagicMock(side_effect=submit_store1)
        )
        monkeypatch.setattr(
            self.secondary_tier2, "submit_store", MagicMock(side_effect=submit_store2)
        )
        monkeypatch.setattr(
            self.secondary_tier1, "on_request_finished", tier1_on_request_finished
        )
        monkeypatch.setattr(
            self.secondary_tier2, "on_request_finished", tier2_on_request_finished
        )

        self._start_request(ctx)
        self.manager.prepare_store(
            chunks, [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        self.manager.on_request_finished(ctx)

        assert calls == [("primary_finish", ctx.req_id)]
        tier1_on_request_finished.assert_not_called()
        tier2_on_request_finished.assert_not_called()

        # Completing only a subset of the admitted keys must not finalize yet.
        self.manager.complete_store(
            [chunks[0]], [16], ctx, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        tier1_on_request_finished.assert_not_called()
        tier2_on_request_finished.assert_not_called()
        assert ctx.req_id in self.manager._req_state

        self.manager.complete_store(
            [chunks[1]], [32], ctx, trigger=StoreTrigger.ON_COMPUTE, success=True
        )

        assert calls == [
            ("primary_finish", ctx.req_id),
            ("submit_store_1", ctx.req_id),
            ("submit_store_2", ctx.req_id),
            ("submit_store_1", ctx.req_id),
            ("submit_store_2", ctx.req_id),
            ("secondary_finish_1", ctx.req_id),
            ("secondary_finish_2", ctx.req_id),
        ]
        assert ctx.req_id not in self.manager._req_state

    def test_failed_store_finalizes_finished_request(self, manager_setup, monkeypatch):
        """Failed primary stores still unblock secondary finalization."""
        chunks = to_keys(range(2))
        ctx = ReqContext(req_id="req_failed_store_finalize")

        tier1_submit_store = MagicMock(wraps=self.secondary_tier1.submit_store)
        tier2_submit_store = MagicMock(wraps=self.secondary_tier2.submit_store)
        tier1_on_request_finished = MagicMock(
            wraps=self.secondary_tier1.on_request_finished
        )
        tier2_on_request_finished = MagicMock(
            wraps=self.secondary_tier2.on_request_finished
        )
        monkeypatch.setattr(self.secondary_tier1, "submit_store", tier1_submit_store)
        monkeypatch.setattr(self.secondary_tier2, "submit_store", tier2_submit_store)
        monkeypatch.setattr(
            self.secondary_tier1, "on_request_finished", tier1_on_request_finished
        )
        monkeypatch.setattr(
            self.secondary_tier2, "on_request_finished", tier2_on_request_finished
        )

        self._start_request(ctx)
        self.manager.prepare_store(
            chunks, [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        self.manager.on_request_finished(ctx)

        tier1_on_request_finished.assert_not_called()
        tier2_on_request_finished.assert_not_called()

        # Quarantine the first key and fail the second separately: finalization
        # waits until every admitted key finishes.
        self.manager.on_step_end(
            StepEndContext(
                transfers=[
                    CompletedTransfer(
                        keys=[chunks[0]],
                        positions=[16],
                        req_context=ctx,
                        trigger=StoreTrigger.ON_COMPUTE,
                        success=False,
                        fatal=True,
                    )
                ]
            )
        )
        tier1_on_request_finished.assert_not_called()
        tier2_on_request_finished.assert_not_called()
        assert ctx.req_id in self.manager._req_state

        self.manager.complete_store(
            [chunks[1]], [32], ctx, trigger=StoreTrigger.ON_COMPUTE, success=False
        )

        tier1_submit_store.assert_not_called()
        tier2_submit_store.assert_not_called()
        tier1_on_request_finished.assert_called_once_with(ctx)
        tier2_on_request_finished.assert_called_once_with(ctx)
        assert ctx.req_id not in self.manager._req_state

    def test_zero_store_request_finalizes_immediately(self, manager_setup, monkeypatch):
        """Requests with no pending stores finalize secondary tiers immediately."""
        ctx = ReqContext(req_id="req_zero_store_finalize")

        tier1_on_request_finished = MagicMock(
            wraps=self.secondary_tier1.on_request_finished
        )
        tier2_on_request_finished = MagicMock(
            wraps=self.secondary_tier2.on_request_finished
        )
        monkeypatch.setattr(
            self.secondary_tier1, "on_request_finished", tier1_on_request_finished
        )
        monkeypatch.setattr(
            self.secondary_tier2, "on_request_finished", tier2_on_request_finished
        )

        self._start_request(ctx)
        self.manager.on_request_finished(ctx)

        tier1_on_request_finished.assert_called_once_with(ctx)
        tier2_on_request_finished.assert_called_once_with(ctx)
        assert ctx.req_id not in self.manager._req_state

    def test_reset_cache_finalizes_delayed_secondary_request(
        self, manager_setup, monkeypatch
    ):
        """reset_cache abandons pending primary stores and finalizes secondaries."""
        chunks = to_keys(range(2))
        ctx = ReqContext(req_id="req_reset_finalize_secondary")

        tier1_on_request_finished = MagicMock(
            wraps=self.secondary_tier1.on_request_finished
        )
        tier2_on_request_finished = MagicMock(
            wraps=self.secondary_tier2.on_request_finished
        )
        monkeypatch.setattr(
            self.secondary_tier1, "on_request_finished", tier1_on_request_finished
        )
        monkeypatch.setattr(
            self.secondary_tier2, "on_request_finished", tier2_on_request_finished
        )

        self._start_request(ctx)
        self.manager.prepare_store(
            chunks, [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        self.manager.on_request_finished(ctx)

        tier1_on_request_finished.assert_not_called()
        tier2_on_request_finished.assert_not_called()

        self.manager.reset_cache()

        tier1_on_request_finished.assert_called_once_with(ctx)
        tier2_on_request_finished.assert_called_once_with(ctx)
        assert self.manager._req_state == {}

    @pytest.mark.parametrize("mode", ["immediate", "deferred", "reset"])
    def test_on_request_finished_forwards_finish_context_to_secondaries(
        self, manager_setup, monkeypatch, mode: str
    ):
        """Secondary tiers receive the finish-time ReqContext, not the start one."""
        chunks = to_keys(range(2))
        start_ctx = ReqContext(
            req_id=f"req_finish_ctx_{mode}",
            num_computed_tokens=0,
            num_in_flight_tokens=0,
            num_prompt_tokens=64,
            num_tokens=64,
        )
        finish_ctx = ReqContext(
            req_id=start_ctx.req_id,
            num_computed_tokens=80,
            num_in_flight_tokens=0,
            num_prompt_tokens=64,
            num_tokens=80,
        )

        tier1_finish = MagicMock(wraps=self.secondary_tier1.on_request_finished)
        tier2_finish = MagicMock(wraps=self.secondary_tier2.on_request_finished)
        monkeypatch.setattr(self.secondary_tier1, "on_request_finished", tier1_finish)
        monkeypatch.setattr(self.secondary_tier2, "on_request_finished", tier2_finish)

        self._start_request(start_ctx)
        if mode != "immediate":
            self.manager.prepare_store(
                chunks, [16, 32], start_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
        self.manager.on_request_finished(finish_ctx)

        if mode == "deferred":
            self.manager.complete_store(
                chunks,
                [16, 32],
                finish_ctx,
                trigger=StoreTrigger.ON_COMPUTE,
                success=True,
            )
        elif mode == "reset":
            self.manager.reset_cache()

        tier1_finish.assert_called_once_with(finish_ctx)
        tier2_finish.assert_called_once_with(finish_ctx)

    def test_reset_cache_clears_pending_primary_stores_for_active_request(
        self, manager_setup, monkeypatch
    ):
        """reset_cache drops active pending stores so resumed requests finalize."""
        initial_chunks = to_keys(range(2))
        resumed_chunks = to_keys(range(2, 4))
        ctx = ReqContext(req_id="req_reset_resume")

        tier1_on_request_finished = MagicMock(
            wraps=self.secondary_tier1.on_request_finished
        )
        tier2_on_request_finished = MagicMock(
            wraps=self.secondary_tier2.on_request_finished
        )
        monkeypatch.setattr(
            self.secondary_tier1, "on_request_finished", tier1_on_request_finished
        )
        monkeypatch.setattr(
            self.secondary_tier2, "on_request_finished", tier2_on_request_finished
        )

        self._start_request(ctx)
        self.manager.prepare_store(
            initial_chunks, [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        assert self.manager._req_state[ctx.req_id].pending_primary_store_keys == 2

        self.manager.reset_cache()

        assert ctx.req_id in self.manager._req_state
        assert self.manager._req_state[ctx.req_id].pending_primary_store_keys == 0
        tier1_on_request_finished.assert_not_called()
        tier2_on_request_finished.assert_not_called()

        self.manager.prepare_store(
            resumed_chunks, [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        self.manager.complete_store(
            resumed_chunks, [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        self.manager.on_request_finished(ctx)

        tier1_on_request_finished.assert_called_once_with(ctx)
        tier2_on_request_finished.assert_called_once_with(ctx)
        assert ctx.req_id not in self.manager._req_state

    def test_on_new_request_lifecycle(self, manager_setup, monkeypatch):
        """Policy defaults to CHUNK_LEVEL, escalates when a tier requests it,
        and is cleaned up on on_request_finished."""
        # Default: all tiers return CHUNK_LEVEL
        ctx = ReqContext(req_id="req_policy_lifecycle")
        result = self.manager.on_new_request(ctx)
        assert result.policy == OffloadPolicy.CHUNK_LEVEL
        assert self.manager._req_state[ctx.req_id].request_level_tiers is None
        self.manager.on_request_finished(ctx)
        assert ctx.req_id not in self.manager._req_state

        # Escalate: tier1 requests REQUEST_LEVEL
        monkeypatch.setattr(
            self.secondary_tier1,
            "on_new_request",
            lambda req_context: SecondaryTierRequestContext(
                policy=OffloadPolicy.REQUEST_LEVEL
            ),
        )

        ctx = ReqContext(req_id="req_policy_lifecycle_2")
        result = self.manager.on_new_request(ctx)
        assert result.policy == OffloadPolicy.REQUEST_LEVEL
        assert self.manager._req_state[ctx.req_id].request_level_tiers == {0}

        # Cleanup
        self.manager.on_request_finished(ctx)
        assert ctx.req_id not in self.manager._req_state

    @pytest.mark.parametrize("new_ids", [(), (3, 4)], ids=["fully_warm", "mixed"])
    def test_prepare_store_cascades_existing_chunks_to_request_level_tiers(
        self, manager_setup, monkeypatch, new_ids
    ):
        """prepare_store cascades hit chunks to request-level tiers only.

        The fully-warm case is the producer shape from issue #52808: nothing is
        new, so primary returns an empty keys_to_store and no GPU->primary
        transfer runs. A request-level tier must still be handed the chunks,
        otherwise a peer waiting on them has nothing to fetch.
        """
        # Store some chunks to primary first
        existing_chunks = to_keys(range(3))
        self._start_request()
        result = self.manager.prepare_store(
            existing_chunks,
            [16, 32, 48],
            _CTX,
            trigger=StoreTrigger.ON_COMPUTE,
        )
        assert result is not None
        self.manager.complete_store(
            existing_chunks,
            [16, 32, 48],
            _CTX,
            trigger=StoreTrigger.ON_COMPUTE,
            success=True,
        )
        # Drain cascade completions
        self._simulate_on_schedule_end()

        # Make tier1 request-level, tier2 stays chunk-level
        monkeypatch.setattr(
            self.secondary_tier1,
            "on_new_request",
            lambda req_context: SecondaryTierRequestContext(
                policy=OffloadPolicy.REQUEST_LEVEL
            ),
        )

        ctx = ReqContext(req_id="req_cascade")
        self.manager.on_new_request(ctx)

        # Spy on submit_store
        tier1_submit_store = MagicMock(wraps=self.secondary_tier1.submit_store)
        tier2_submit_store = MagicMock(wraps=self.secondary_tier2.submit_store)
        monkeypatch.setattr(self.secondary_tier1, "submit_store", tier1_submit_store)
        monkeypatch.setattr(self.secondary_tier2, "submit_store", tier2_submit_store)

        # Call prepare_store with existing + new chunks
        new_chunks = to_keys(new_ids)
        all_chunks = existing_chunks + new_chunks
        result = self.manager.prepare_store(
            all_chunks, positions_for(all_chunks), ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None
        assert set(result.keys_to_store) == set(new_chunks)

        # Only tier1 (request-level) should get existing chunks cascaded now.
        # New chunks are cascaded to ALL tiers later via complete_store().
        tier1_submit_store.assert_called_once()
        job_metadata = tier1_submit_store.call_args.args[0]
        assert set(job_metadata.keys) == set(existing_chunks)

        # tier2 (chunk-level) does not get existing chunks here.
        tier2_submit_store.assert_not_called()

    def _make_request_level_request(
        self,
        monkeypatch: pytest.MonkeyPatch,
        req_id: str,
    ) -> ReqContext:
        """Start a request for which tier1 asks for request-level offloading,
        with tier1's submit_store wrapped so the cascade can be observed."""
        monkeypatch.setattr(
            self.secondary_tier1,
            "on_new_request",
            lambda req_context: SecondaryTierRequestContext(
                policy=OffloadPolicy.REQUEST_LEVEL
            ),
        )
        ctx = ReqContext(req_id=req_id)
        self.manager.on_new_request(ctx)
        monkeypatch.setattr(
            self.secondary_tier1,
            "submit_store",
            MagicMock(wraps=self.secondary_tier1.submit_store),
        )
        return ctx

    def _cascaded_keys_for(self, req_id: str) -> list[set[OffloadKey]]:
        """Key sets tier1 was asked to store on behalf of `req_id`."""
        # _make_request_level_request() wrapped submit_store in a MagicMock.
        submit_store = self.secondary_tier1.submit_store
        assert isinstance(submit_store, MagicMock)
        return [
            set(call.args[0].keys)
            for call in submit_store.call_args_list
            if call.args[0].req_context.req_id == req_id
        ]

    def test_cascade_rejects_retry_from_primary(self, manager_setup, monkeypatch):
        """RETRY would be parked with no guarantee of ever draining, so the
        cascade refuses it. No real primary tier returns it, so this is the one
        disposition that has to be forced."""
        keys = to_keys(range(3))
        self._start_request()
        assert (
            self.manager.prepare_store(
                keys, [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        self.manager.complete_store(
            keys, [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        self._simulate_on_schedule_end()

        ctx = self._make_request_level_request(monkeypatch, "req_cascade")
        monkeypatch.setattr(
            self.manager.primary_tier,
            "lookup",
            lambda keys, req_context: [LookupResult.RETRY] * len(keys),
        )

        with pytest.raises(AssertionError):
            self.manager._cascade_existing_chunks_to_request_level_tiers(
                keys, {}, ctx, {0}
            )

    def _start_in_flight_primary_write(self, keys: list[OffloadKey]) -> ReqContext:
        """Leave a GPU->primary write for `keys` open, so they look present to
        prepare_store but are not yet readable."""
        writer_ctx = ReqContext(req_id="req_writer")
        self._start_request(writer_ctx)
        assert (
            self.manager.prepare_store(
                keys, positions_for(keys), writer_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        return writer_ctx

    def test_cascade_defers_keys_whose_primary_write_is_in_flight(
        self, manager_setup, monkeypatch
    ):
        """A key another request is still writing must reach the peer once the
        write lands, not be dropped: prepare_store already counts it as stored
        and the scheduler advances past its chunk, so nothing re-offers it."""
        keys = to_keys(range(3))
        writer_ctx = self._start_in_flight_primary_write(keys)

        ctx = self._make_request_level_request(monkeypatch, "req_cascade")
        result = self.manager.prepare_store(
            keys, [16, 32, 48], ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None
        assert not result.keys_to_store
        assert not self._cascaded_keys_for(ctx.req_id)

        self.manager.complete_store(
            keys,
            [16, 32, 48],
            writer_ctx,
            trigger=StoreTrigger.ON_COMPUTE,
            success=True,
        )
        self._simulate_on_schedule_end()

        assert self._cascaded_keys_for(ctx.req_id) == [set(keys)]

    @pytest.mark.parametrize("latest_call", ["prepare_store", "lookup"])
    def test_deferred_cascade_forwards_the_latest_context(
        self, manager_setup, monkeypatch, latest_call
    ):
        """A deferred cascade keeps the store's positions and the latest counts."""
        keys = to_keys(range(3))
        writer_ctx = self._start_in_flight_primary_write(keys)
        ctx = self._make_request_level_request(monkeypatch, "req_cascade")
        later = ReqContext(req_id=ctx.req_id, num_computed_tokens=48)

        store_ctx = later if latest_call == "prepare_store" else ctx
        result = self.manager.prepare_store(
            keys, [16, 32, 48], store_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None
        assert not result.keys_to_store
        if latest_call == "lookup":
            assert self.manager.lookup([keys[0]], later)[0] is LookupResult.HIT_PENDING
        self.manager.complete_store(
            keys,
            [16, 32, 48],
            writer_ctx,
            trigger=StoreTrigger.ON_COMPUTE,
            success=True,
        )
        self._simulate_on_schedule_end()

        submit_store = self.secondary_tier1.submit_store
        assert isinstance(submit_store, MagicMock)
        [job] = [
            call.args[0]
            for call in submit_store.call_args_list
            if call.args[0].req_context.req_id == ctx.req_id
        ]
        assert job.req_context.num_computed_tokens == 48
        assert job.positions == {keys[0]: 16, keys[1]: 32, keys[2]: 48}

    def test_deferred_cascade_holds_request_from_finalization(
        self, manager_setup, monkeypatch
    ):
        """A request that finishes with keys still deferred must stay alive, or
        its tiers are torn down before the peer is ever served."""
        keys = to_keys(range(3))
        writer_ctx = self._start_in_flight_primary_write(keys)

        ctx = self._make_request_level_request(monkeypatch, "req_cascade")
        result = self.manager.prepare_store(
            keys, [16, 32, 48], ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None
        assert not result.keys_to_store
        self.manager.on_request_finished(ctx)

        assert ctx.req_id in self.manager._req_state
        assert self.manager.has_pending_work()

        self.manager.complete_store(
            keys,
            [16, 32, 48],
            writer_ctx,
            trigger=StoreTrigger.ON_COMPUTE,
            success=True,
        )
        self._simulate_on_schedule_end()

        assert self._cascaded_keys_for(ctx.req_id) == [set(keys)]
        assert ctx.req_id not in self.manager._req_state

    def test_cascade_drops_deferred_keys_whose_primary_write_failed(
        self, manager_setup, monkeypatch
    ):
        """A failed write frees the chunk, so the deferred key resolves to MISS
        and the request finalizes instead of parking forever."""
        keys = to_keys(range(3))
        writer_ctx = self._start_in_flight_primary_write(keys)

        ctx = self._make_request_level_request(monkeypatch, "req_cascade")
        result = self.manager.prepare_store(
            keys, [16, 32, 48], ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None
        assert not result.keys_to_store
        self.manager.on_request_finished(ctx)

        self.manager.complete_store(
            keys,
            [16, 32, 48],
            writer_ctx,
            trigger=StoreTrigger.ON_COMPUTE,
            success=False,
        )
        self._simulate_on_schedule_end()

        assert not self._cascaded_keys_for(ctx.req_id)
        assert ctx.req_id not in self.manager._req_state
        assert not self.manager.has_pending_work()

    def test_reset_cache_clears_orchestrator_state(self, manager_setup, monkeypatch):
        """reset_cache wipes every kind of orchestrator state and resets
        primary tier; pending submissions are dropped without being sent
        to the secondary tier. Active request state is retained."""
        # Cascade — populates primary chunks and leaves cascade jobs
        # in _jobs (the synchronous example tier has already
        # queued completions); reset_cache's drain loop will pick them up.
        chunks = to_keys(range(3))
        self._start_request()
        self.manager.prepare_store(
            chunks, [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        self.manager.complete_store(
            chunks, [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        assert self.manager._jobs

        # Pending promotion submission (deferred — no on_schedule_end after
        # the commit that staged it).
        promo_chunk = to_keys([99])[0]
        self.secondary_tier1.chunks[promo_chunk] = True
        pending_ctx = ReqContext(req_id="pending")
        self.manager.on_new_request(pending_ctx)
        assert (
            self.manager.lookup([promo_chunk], pending_ctx)[0]
            is LookupResult.HIT_PENDING
        )
        assert self.manager.commit_hits([promo_chunk], [16], pending_ctx) is not None
        assert self.manager._pending_load_submissions

        # Request-level tier registration.
        monkeypatch.setattr(
            self.secondary_tier1,
            "on_new_request",
            lambda req_context: SecondaryTierRequestContext(
                policy=OffloadPolicy.REQUEST_LEVEL
            ),
        )
        rl_ctx = ReqContext(req_id="rl")
        self.manager.on_new_request(rl_ctx)
        assert self.manager._req_state[rl_ctx.req_id].request_level_tiers == {0}

        # Mark this step as already polled (reset_cache must clear it).
        self.manager._processed_jobs_this_step = True

        # Spy: pending submission must NOT reach the tier.
        tier1_submit_load = MagicMock(wraps=self.secondary_tier1.submit_load)
        monkeypatch.setattr(self.secondary_tier1, "submit_load", tier1_submit_load)

        self.manager.reset_cache()

        # Orchestrator state cleared.
        assert self.manager._jobs == {}
        assert self.manager._pending_load_submissions == {}
        assert not any(state.plan_sources for state in self.manager._req_state.values())
        assert set(self.manager._req_state) == {
            _CTX.req_id,
            rl_ctx.req_id,
            pending_ctx.req_id,
        }
        assert self.manager._processed_jobs_this_step is False

        # Primary tier reset to a fresh state.
        assert self.primary_tier._get_num_free_chunks() == self.primary_tier._num_chunks
        for chunk in chunks:
            assert self.primary_tier.lookup([chunk], _CTX)[0] is LookupResult.MISS

        # Pending submission was dropped, not submitted.
        tier1_submit_load.assert_not_called()

    def test_reset_cache_drains_all_tiers(self, manager_setup, monkeypatch):
        """reset_cache must drain each secondary tier before resetting
        the primary tier so no tier I/O is touching primary memory.
        Without the drain, an in-flight transfer could write into, or
        read junk from, a primary slot that the post-reset path has
        reallocated.
        """
        tier1_drain_jobs = MagicMock(wraps=self.secondary_tier1.drain_jobs)
        tier2_drain_jobs = MagicMock(wraps=self.secondary_tier2.drain_jobs)
        monkeypatch.setattr(self.secondary_tier1, "drain_jobs", tier1_drain_jobs)
        monkeypatch.setattr(self.secondary_tier2, "drain_jobs", tier2_drain_jobs)

        # Drive a cascade so a job lands in _jobs.
        chunks = to_keys(range(3))
        self._start_request()
        self.manager.prepare_store(
            chunks, [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        self.manager.complete_store(
            chunks, [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        assert self.manager._jobs

        self.manager.reset_cache()

        tier1_drain_jobs.assert_called_once()
        tier2_drain_jobs.assert_called_once()
        assert self.manager._jobs == {}

    @pytest.mark.parametrize(
        "load_tier_filter",
        [
            TierFilter(matchers=(TierMatcher(medium=Medium.STORAGE),)),
            TierFilter(matchers=()),
        ],
        ids=["non_matching_medium", "empty_no_load"],
    )
    def test_tier_filter_skips_filtered_secondary(
        self, manager_setup, monkeypatch, load_tier_filter
    ):
        """Filter excluding secondary medium returns MISS from secondaries
        even when they hold the chunk; primary is unaffected."""
        chunks = to_keys(range(2))
        # Put one chunk in primary, one only in secondary
        self._start_request()
        self.manager.prepare_store(
            chunks[:1], [16], _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        self.manager.complete_store(
            chunks[:1], [16], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        self.secondary_tier1.chunks[chunks[1]] = True

        # Secondaries have medium=CPU, so load_tier_filter skips them.
        tier1_lookup = MagicMock(wraps=self.secondary_tier1.lookup)
        monkeypatch.setattr(self.secondary_tier1, "lookup", tier1_lookup)

        ctx = ReqContext(req_id="r1", load_tier_filter=load_tier_filter)
        assert self.manager.lookup([chunks[0]], ctx)[0] is LookupResult.HIT
        assert self.manager.lookup([chunks[1]], ctx)[0] is LookupResult.MISS
        tier1_lookup.assert_not_called()

    @pytest.mark.parametrize(
        "load_tier_filter",
        [
            TierFilter.ALL,
            TierFilter(matchers=(TierMatcher(medium=Medium.CPU),)),
            TierFilter(matchers=(TierMatcher(),)),
        ],
        ids=["all", "explicit_cpu", "unconstrained_matcher"],
    )
    def test_tier_filter_allows_matching_secondary(
        self, manager_setup, monkeypatch, load_tier_filter
    ):
        """Filter that matches the secondary's medium allows lookup."""
        chunks = to_keys(range(1))
        self.secondary_tier1.chunks[chunks[0]] = True

        tier1_lookup = MagicMock(wraps=self.secondary_tier1.lookup)
        monkeypatch.setattr(self.secondary_tier1, "lookup", tier1_lookup)

        ctx = ReqContext(req_id="r2", load_tier_filter=load_tier_filter)
        self.manager.on_new_request(ctx)
        assert self.manager.lookup([chunks[0]], ctx)[0] is LookupResult.HIT_PENDING
        tier1_lookup.assert_called()

    def test_commit_hits_reports_the_recorded_provenance(self, manager_setup):
        resident, secondary = to_keys([30, 31])
        self._start_request()
        self.manager.prepare_store(
            [resident], [16], _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        self.manager.complete_store(
            [resident], [16], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        self._simulate_on_schedule_end()
        self.secondary_tier1.chunks[secondary] = True
        # The walk finds the secondary copy; the commit promotes it and
        # records its origin.
        assert self.manager.lookup([secondary], _CTX)[0] is LookupResult.HIT_PENDING

        sources = self.manager.commit_hits(
            [resident, secondary], [16, 32], _CTX
        ).sources

        assert sources == {
            resident: CacheHitSource.HOST,
            secondary: self.secondary_tier1.cache_hit_source,
        }

    def test_commit_hits_refuses_the_set_when_a_key_is_missing(self, manager_setup):
        resident, missing = to_keys([32, 33])
        self._start_request()
        self.manager.prepare_store(
            [resident], [16], _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        self.manager.complete_store(
            [resident], [16], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        self._simulate_on_schedule_end()

        assert self.manager.commit_hits([resident, missing], [16, 32], _CTX) is None
        assert self.manager._req_state[_CTX.req_id].plan_sources == {}

    def test_commit_hits_empty_set_releases_the_plan(self, manager_setup):
        chunk = to_keys([34])[0]
        self._start_request()
        self.manager.prepare_store([chunk], [16], _CTX, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.complete_store(
            [chunk], [16], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        self._simulate_on_schedule_end()
        assert self.manager.commit_hits([chunk], [16], _CTX) is not None

        assert self.manager.commit_hits((), (), _CTX) is None
        assert self.manager._req_state[_CTX.req_id].plan_sources == {}

    def test_commit_hits_repeat_reconciles_the_plan(self, manager_setup):
        kept, dropped = to_keys([35, 36])
        self._start_request()
        for key, position in ((kept, 16), (dropped, 32)):
            self.manager.prepare_store(
                [key], [position], _CTX, trigger=StoreTrigger.ON_COMPUTE
            )
            self.manager.complete_store(
                [key], [position], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
            )
        self._simulate_on_schedule_end()

        assert self.manager.commit_hits([kept, dropped], [16, 32], _CTX) is not None
        assert self.manager.commit_hits([kept], [16], _CTX).sources == {
            kept: CacheHitSource.HOST
        }
        assert set(self.manager._req_state[_CTX.req_id].plan_sources) == {kept}

    def _commit_then_evict(self, chunk: OffloadKey, cascade: bool) -> None:
        """Commit `chunk` (stored through the manager, so cascaded to the
        secondary tiers, if `cascade`), release the plan's pins, and evict
        it from the primary."""
        self._start_request()
        if cascade:
            trigger = StoreTrigger.ON_COMPUTE
            self.manager.prepare_store([chunk], [16], _CTX, trigger=trigger)
            self.manager.complete_store(
                [chunk], [16], _CTX, trigger=trigger, success=True
            )
            self._simulate_on_schedule_end()
        else:
            assert self.primary_tier.prepare_write([chunk], {}, _CTX) is not None
            self.primary_tier.complete_write([chunk], {}, _CTX, success=True)
        assert self.manager.commit_hits([chunk], [16], _CTX) is not None
        self.manager.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=set()
            )
        )
        # Evict the key by filling the primary tier.
        for key in to_keys(range(60, 65)):
            assert self.primary_tier.prepare_write([key], {}, _CTX) is not None
            self.primary_tier.complete_write([key], {}, _CTX, success=True)
        assert self.primary_tier.lookup([chunk], _CTX)[0] is LookupResult.MISS

    def test_repeat_commit_repromotes_an_evicted_recorded_key(self, manager_setup):
        """A key the plan recorded but that was evicted while the request
        waited is promoted again from its secondary copy at the next commit,
        instead of refusing the set."""
        chunk = to_keys([47])[0]
        self._commit_then_evict(chunk, cascade=True)

        assert self.manager.commit_hits([chunk], [16], _CTX) is not None
        assert chunk in self.manager._inflight_promotion_keys

    def test_repeat_commit_refuses_an_evicted_key_held_nowhere(self, manager_setup):
        """An evicted key with no secondary copy refuses the commit, so the
        request recomputes."""
        chunk = to_keys([48])[0]
        self._commit_then_evict(chunk, cascade=False)

        assert self.manager.commit_hits([chunk], [16], _CTX) is None
        assert chunk not in self.manager._inflight_promotion_keys

    def test_promotion_keys_lifecycle(self, manager_setup):
        """_inflight_promotion_keys tracks in-flight promotions.

        Lifecycle: two keys committed across two requests → both appear in
        _inflight_promotion_keys → on_schedule_end flushes and completes → both cleared.
        Then a third commit without a flush is followed by reset_cache to verify
        pending (not-yet-flushed) keys are also cleared.
        """
        key1 = to_keys([1])[0]
        key2 = to_keys([2])[0]
        key3 = to_keys([3])[0]
        self.secondary_tier1.chunks[key1] = True
        self.secondary_tier1.chunks[key2] = True

        # req1 commits key1
        ctx1 = ReqContext(req_id="r1")
        self._start_request(ctx1)
        self._commit_promotion([key1], ctx1)
        assert key1 in self.manager._inflight_promotion_keys

        # req2 commits key2 — both keys now in _inflight_promotion_keys
        ctx2 = ReqContext(req_id="r2")
        self._start_request(ctx2)
        self._commit_promotion([key2], ctx2)
        assert key1 in self.manager._inflight_promotion_keys
        assert key2 in self.manager._inflight_promotion_keys

        # Flush submissions; Example tier completes synchronously on next step
        self._simulate_on_schedule_end()
        self._simulate_on_schedule_end()

        # Both cleared after job completion
        assert key1 not in self.manager._inflight_promotion_keys
        assert key2 not in self.manager._inflight_promotion_keys

        # Commit key3 without flushing → pending but not yet a registered job
        self.secondary_tier1.chunks[key3] = True
        ctx3 = ReqContext(req_id="r3")
        self._start_request(ctx3)
        self._commit_promotion([key3], ctx3)
        assert key3 in self.manager._inflight_promotion_keys
        assert self.manager._pending_load_submissions

        # reset_cache must clear _inflight_promotion_keys even for unflushed keys
        self.manager.reset_cache()
        assert key3 not in self.manager._inflight_promotion_keys
        assert not self.manager._pending_load_submissions


class TestTieringOffloadingWithoutSecondaryTiers:
    """Test TieringOffloadingManager with no secondary tiers (backward compat)."""

    def test_works_without_secondary_tiers(self):
        """Test that manager works with empty secondary_tiers list."""
        primary_tier = CPUPrimaryTierOffloadingManager(
            num_chunks=5, mmap_region=_mock_mmap_region(5)
        )

        # Create manager with no secondary tiers
        manager = TieringOffloadingManager(
            lock=threading.Lock(), primary_tier=primary_tier, secondary_tiers=[]
        )

        chunks = to_keys(range(3))

        # Should work like a regular OffloadingManager
        manager.on_new_request(_CTX)
        result = manager.prepare_store(
            chunks, [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None
        manager.complete_store(
            chunks, [16, 32, 48], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )

        assert count_hits(manager, chunks) == 3


@pytest.mark.parametrize(
    "raw,expected",
    [
        (
            [{"medium": "storage"}],
            TierFilter(matchers=(TierMatcher(medium=Medium.STORAGE),)),
        ),
        (
            [{"medium": "CPU"}],
            TierFilter(matchers=(TierMatcher(medium=Medium.CPU),)),
        ),
        (
            [{}],
            TierFilter(matchers=(TierMatcher(),)),
        ),
        (
            [{"medium": "storage", "locality": "local"}],
            TierFilter(
                matchers=(TierMatcher(medium=Medium.STORAGE, locality=Locality.LOCAL),)
            ),
        ),
        (
            [{"medium": "cpu"}, {"medium": "storage"}],
            TierFilter(
                matchers=(
                    TierMatcher(medium=Medium.CPU),
                    TierMatcher(medium=Medium.STORAGE),
                )
            ),
        ),
        (
            [],
            TierFilter(matchers=()),
        ),
    ],
    ids=[
        "medium_storage",
        "medium_cpu_uppercase",
        "unconstrained",
        "with_locality",
        "multiple_matchers",
        "empty_list_deny_all",
    ],
)
def test_parse_tier_filter_valid(raw, expected):
    assert _parse_tier_filter(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "not a list",
        [{"medium": "unknown"}],
        [{"locality": "nowhere"}],
    ],
    ids=["non_list", "invalid_medium", "invalid_locality"],
)
def test_parse_tier_filter_invalid_returns_all(raw):
    assert _parse_tier_filter(raw) is TierFilter.ALL


def test_parse_tier_filter_skips_bad_entries():
    result = _parse_tier_filter(
        [
            {"medium": "storage"},
            "not a dict",
            {"medium": "bogus"},
            {"medium": "cpu"},
        ]
    )
    assert result.matchers == (
        TierMatcher(medium=Medium.STORAGE),
        TierMatcher(medium=Medium.CPU),
    )


class TestPromotionAllocation:
    """Unit tests for TieringOffloadingManager._promotion_allocation."""

    def _make_manager(self, num_chunks: int, manager_lock: threading.Lock):
        mmap = _mock_mmap_region(num_chunks)
        primary = CPUPrimaryTierOffloadingManager(
            num_chunks=num_chunks, mmap_region=mmap
        )

        parent_ctx = _parent_ctx(mmap.create_kv_memoryview(), manager_lock)
        secondary_tiers = [
            ExampleSecondaryTierManager(
                offloading_spec=_MOCK_OFFLOADING_SPEC,
                parent_ctx=parent_ctx,
                tier_type="example",
            )
        ]

        return TieringOffloadingManager(
            lock=manager_lock,
            primary_tier=primary,
            secondary_tiers=secondary_tiers,
        ), mmap

    def test_returns_none_and_fires_failure_metric_when_primary_full(
        self, manager_lock
    ):
        """When prepare_write returns None (primary full), _promotion_allocation
        returns None and increments the allocation-failure counter."""
        num_chunks = 1
        manager, mmap = self._make_manager(num_chunks, manager_lock)

        req_ctx = ReqContext(req_id="req")
        key = to_keys([1])[0]

        # Fill the single primary chunk so prepare_write returns None
        out = manager.primary_tier.prepare_store(
            [key], [16], req_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        assert out is not None

        failure_key = TieringOffloadingMetrics.PROMOTION_ALLOCATION_FAILURES
        assert manager._metrics._stats._values.get(failure_key, {}).get((), 0) == 0

        # Trigger a failure.
        result = manager._promotion_allocation(0, to_keys([2]), {}, req_ctx)
        assert result is None
        assert manager._metrics._stats._values.get(failure_key, {}).get((), 0) == 1

        # Release blocks by completing the store
        manager.primary_tier.complete_store(
            [key], [16], req_ctx, trigger=StoreTrigger.ON_COMPUTE, success=True
        )

    def test_allocation_records_chunk_count_metric(self, manager_lock):
        """_promotion_allocation records the chunk count for every promotion:
        eager tiers call it at initiate, deferred tiers via the job's alloc_fn
        when materialize() redeems the claim."""
        num_chunks = 4
        manager, mmap = self._make_manager(num_chunks, manager_lock)
        req_ctx = ReqContext(req_id="req")
        key = to_keys([1])[0]

        tier_state = manager._metrics._tier_states[0]
        assert tier_state.primary_write_chunk_count == 0

        result = manager._promotion_allocation(0, [key], {}, req_ctx)

        assert result is not None
        keys_out, chunk_ids_out = result
        assert key in keys_out
        assert len(chunk_ids_out) > 0
        assert tier_state.primary_write_chunk_count == len(chunk_ids_out)


def test_tiering_manager_reports_one_config_info_series_for_each_tier(manager_lock):
    """The info metric holds one series for each tier, and the tier label tells
    the series apart. A tier cannot know its own index, so the manager adds the
    label. A tier fills the names it owns only. The primary tier here gets no
    configuration, so it adds no label of its own. See
    test_tiering_primary_tier_publishes_the_cpu_labels in test_factory.py for
    the labels it adds with one."""
    mock_region = _mock_mmap_region(5)
    primary_tier = CPUPrimaryTierOffloadingManager(
        num_chunks=5, mmap_region=mock_region
    )
    parent_ctx = _parent_ctx(mock_region.create_kv_memoryview(), manager_lock)
    secondary_tiers = [
        MetricsSecondaryTierManager(
            offloading_spec=_MOCK_OFFLOADING_SPEC,
            parent_ctx=parent_ctx,
            tier_type="test_metrics",
        )
        for _ in range(2)
    ]
    manager = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=primary_tier,
        secondary_tiers=secondary_tiers,
    )

    assert manager.config_info() == [
        {"tier": "0:primary"},
        {"tier": "1:test_metrics", "path": "/mnt/test_metrics"},
        {"tier": "2:test_metrics", "path": "/mnt/test_metrics"},
    ]


def test_tiering_manager_reports_the_primary_series_with_no_secondary_tier():
    """A tiering manager runs with no secondary tier, and the info metric then
    holds the primary series alone. The series still carries the tier label, so
    the frontend publishes one series and not a bare metric."""
    mock_region = _mock_mmap_region(5)
    manager = TieringOffloadingManager(
        lock=threading.Lock(),
        primary_tier=CPUPrimaryTierOffloadingManager(
            num_chunks=5, mmap_region=mock_region
        ),
        secondary_tiers=[],
    )

    assert manager.config_info() == [{"tier": "0:primary"}]


def test_tiering_manager_reports_each_secondary_tier_ready(manager_lock):
    """Every stats payload carries one series per secondary tier, labeled like
    the info metric. The connector reports the primary tier."""
    mock_region = _mock_mmap_region(5)
    parent_ctx = _parent_ctx(mock_region.create_kv_memoryview(), manager_lock)
    secondary_tiers = [
        MetricsSecondaryTierManager(
            offloading_spec=_MOCK_OFFLOADING_SPEC,
            parent_ctx=parent_ctx,
            tier_type="test_metrics",
        )
        for _ in range(2)
    ]
    manager = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=CPUPrimaryTierOffloadingManager(
            num_chunks=5, mmap_region=mock_region
        ),
        secondary_tiers=secondary_tiers,
    )

    for _ in range(2):
        stats = manager.get_stats()
        assert stats is not None
        assert stats.data["data"][TieringOffloadingMetrics.TIER_READY] == {
            ("1:test_metrics",): 1,
            ("2:test_metrics",): 1,
        }


def test_tiering_manager_reports_a_deferred_tier_ready_once_registered(
    deferred_tiering_manager, manager_lock, monkeypatch
):
    """Under async_init an object tier reads not ready until its background
    registration succeeds; a tier set up in its constructor reads ready throughout."""
    create, primary, spec, _ = deferred_tiering_manager
    started = threading.Event()
    release = threading.Event()
    register = MockNixlAgent._register_memory

    def register_after_release(agent, *args, **kwargs):
        started.set()
        assert release.wait(5)
        return register(agent, *args, **kwargs)

    monkeypatch.setattr(MockNixlAgent, "_register_memory", register_after_release)
    tier, _ = _make_tier(
        offloading_spec=spec,
        primary_kv_view=primary.get_kv_memoryview(),
        lock=manager_lock,
    )
    ready = ExampleSecondaryTierManager(
        spec,
        _parent_ctx(primary.get_kv_memoryview(), manager_lock),
        "ready",
        access_mode="write",
    )
    manager = create(tier, ready)

    def tier_ready() -> dict[tuple[str, ...], int | float]:
        with manager.lock:
            stats = manager.get_stats()
        assert stats is not None
        return stats.data["data"][TieringOffloadingMetrics.TIER_READY]

    assert tier_ready() == {("1:obj",): 0, ("2:ready",): 1}
    with manager.lock:
        manager.on_workers_ready()
    assert started.wait(5)
    assert tier_ready() == {("1:obj",): 0, ("2:ready",): 1}
    release.set()
    tier._finish_background_init()
    assert tier_ready() == {("1:obj",): 1, ("2:ready",): 1}


def test_tiering_manager_rejects_a_primary_tier_with_two_info_mappings():
    """This manager holds one primary tier, so two mappings would give two
    series with one tier label. If the two mappings agree on every declared
    name, the frontend cache then collapses them into one series and warns
    about nothing. The unpack fails at engine start instead."""

    class _TwoMappingPrimary(CPUPrimaryTierOffloadingManager):
        def config_info(self):
            return [{"path": "/a"}, {"path": "/b"}]

    mock_region = _mock_mmap_region(5)
    manager = TieringOffloadingManager(
        lock=threading.Lock(),
        primary_tier=_TwoMappingPrimary(num_chunks=5, mmap_region=mock_region),
        secondary_tiers=[],
    )

    with pytest.raises(ValueError):
        manager.config_info()


def test_tiering_manager_keeps_the_tier_label_out_of_the_tier_mapping(manager_lock):
    """The manager adds the tier label to a copy. A tier that returns a stored
    mapping must not gain a foreign key that outlives the call."""

    class _StoredInfoTier(MetricsSecondaryTierManager):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.info: dict[str, str] = {"path": "/mnt/a"}

        def config_info(self):
            return self.info

    mock_region = _mock_mmap_region(5)
    parent_ctx = _parent_ctx(mock_region.create_kv_memoryview(), manager_lock)
    tier = _StoredInfoTier(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        parent_ctx=parent_ctx,
        tier_type="test_metrics",
    )
    manager = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=CPUPrimaryTierOffloadingManager(
            num_chunks=5, mmap_region=mock_region
        ),
        secondary_tiers=[tier],
    )

    manager.config_info()

    assert tier.info == {"path": "/mnt/a"}


def test_tiering_spec_declares_the_config_info_keys_the_manager_fills(manager_lock):
    """The spec declares the info label names in the API-server process, and
    the manager fills the values in the engine process. A drift between the two
    empties every declared label and drops every filled value, so this pins
    both sides to the same literal names. The frontend reads a value by name,
    so the order of the names does not have to agree."""
    tier_configs = [{"type": "test_metrics"}, {"type": "test_metrics"}]
    mock_region = _mock_mmap_region(5)
    parent_ctx = _parent_ctx(mock_region.create_kv_memoryview(), manager_lock)
    manager = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=CPUPrimaryTierOffloadingManager(
            num_chunks=5,
            mmap_region=mock_region,
            info=CPUOffloadingInfo.from_config(
                make_offloading_config(blocks_per_chunk=2, max_model_len=1024),
                num_chunks=5,
                kv_bytes_per_chunk=4096,
            ),
        ),
        secondary_tiers=[
            MetricsSecondaryTierManager(
                offloading_spec=_MOCK_OFFLOADING_SPEC,
                parent_ctx=parent_ctx,
                tier_type=tier_config["type"],
            )
            for tier_config in tier_configs
        ],
    )

    with patch.object(
        SecondaryTierFactory,
        "get_tier_class",
        return_value=MetricsSecondaryTierManager,
    ):
        keys = TieringOffloadingSpec.config_info_keys({"secondary_tiers": tier_configs})

    assert keys == (
        "cpu_num_chunks",
        "cpu_blocks_per_chunk",
        "cpu_kv_cache_size_bytes",
        "cpu_kv_cache_size_tokens",
        "tier",
        "path",
    )
    filled: set[str] = set()
    for info in manager.config_info():
        assert set(info) <= set(keys)
        filled |= set(info)
    assert filled == set(keys)


def test_tiering_spec_passes_each_tier_its_own_config():
    """A tier reads its own parameters out of its own config dict, not out of
    the instance-wide kv_connector_extra_config. A tier that names a label
    after one of its own keys declares nothing from the wrong dict."""
    seen: list[dict] = []

    class _RecordingTier(MetricsSecondaryTierManager):
        @classmethod
        def config_info_keys(cls, extra_config):
            seen.append(extra_config)
            return ()

    tier_configs = [{"type": "test_metrics", "root_dir": "/mnt/a"}]
    with patch.object(
        SecondaryTierFactory, "get_tier_class", return_value=_RecordingTier
    ):
        TieringOffloadingSpec.config_info_keys({"secondary_tiers": tier_configs})

    assert seen == tier_configs


def test_tiering_spec_rejects_a_tier_that_declares_the_reserved_tier_label():
    """TieringOffloadingManager.config_info() writes the tier label over the
    value of a tier, so a tier that declares the name loses its own value with
    no message. The declaration must fail at start-up instead."""

    class _ReservedLabelTier(MetricsSecondaryTierManager):
        @classmethod
        def config_info_keys(cls, extra_config):
            return ("tier",)

    tier_configs = [{"type": "test_metrics"}]
    with (
        patch.object(
            SecondaryTierFactory, "get_tier_class", return_value=_ReservedLabelTier
        ),
        pytest.raises(AssertionError, match="reserved label 'tier'"),
    ):
        TieringOffloadingSpec.config_info_keys({"secondary_tiers": tier_configs})


def test_spec_parses_access_mode_from_extra_config():
    """OffloadingSpec.__init__ parses the connector-level access_mode, so its
    managers can see which directions this instance may transfer."""
    spec = TieringOffloadingSpec(
        make_offloading_config(
            spec_name="TieringOffloadingSpec",
            extra_config={"access_mode": "read"},
        )
    )
    assert spec.access_mode is OffloadAccessMode.READ
    assert spec.access_mode.can_read
    assert not spec.access_mode.can_write


def test_spec_access_mode_defaults_to_readwrite():
    spec = TieringOffloadingSpec(
        make_offloading_config(spec_name="TieringOffloadingSpec")
    )
    assert spec.access_mode is OffloadAccessMode.READWRITE


def test_spec_rejects_invalid_access_mode():
    with pytest.raises(ValueError, match="Invalid access_mode"):
        TieringOffloadingSpec(
            make_offloading_config(
                spec_name="TieringOffloadingSpec",
                extra_config={"access_mode": "both"},
            )
        )


@pytest.mark.parametrize(
    "secondary_tiers", [[], [{"type": "example"}]], ids=["primary", "secondary"]
)
def test_tiering_spec_segments_region_and_skips_scheduler_prefault(
    monkeypatch, request, secondary_tiers
):
    """A secondary tier can still read the worker's bytes after unlink."""
    monkeypatch.setattr(TieringOffloadingSpec, "_shared_region_barrier", MagicMock())
    page = region_module.mmap.PAGESIZE
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", page)
    populated: list[int] = []
    monkeypatch.setattr(
        region_module,
        "_get_populate_write_fn",
        lambda _: lambda mmap_obj, offset, length: populated.append(offset),
    )
    monkeypatch.setattr(
        tiering_spec_module, "LocalCPUEndpoint", lambda **kw: kw["mmap_region"]
    )
    monkeypatch.setattr(
        tiering_spec_module, "CPUOffloadingWorker", lambda **kw: kw["endpoint"]
    )
    config = make_offloading_config(
        spec_name="TieringOffloadingSpec",
        engine_id=f"test-tiering-{uuid.uuid4()}",
        cpu_bytes_to_use=8 * 2 * page,
        worker_kv_bytes_per_block=page,
        extra_config={"secondary_tiers": secondary_tiers},
    )
    worker = cast(
        region_module.SharedOffloadRegion,
        TieringOffloadingSpec(config).create_worker(MagicMock()),
    )
    request.addfinalizer(worker.abort_startup_cleanup)
    paths = [path for path, _, _ in worker._segments]
    assert len(paths) > 1
    assert all(os.path.exists(path) == bool(secondary_tiers) for path in paths)
    worker.base_tensor[-1] = 37
    worker_populated = len(populated)

    manager = TieringOffloadingSpec(config).get_manager(None)
    request.addfinalizer(manager.shutdown)
    assert isinstance(manager, TieringOffloadingManager)
    assert worker_populated > 0 and len(populated) == worker_populated
    assert not any(os.path.exists(path) for path in paths)
    scheduler = manager.primary_tier._mmap_region
    if secondary_tiers:
        assert scheduler is not None and not scheduler.is_pinned
        assert scheduler.base_tensor[-1].item() == 37
    else:
        assert scheduler is None


def test_cascade_store_feeds_backpressure_only_written_bytes(
    tmp_path, manager_lock, monkeypatch
):
    """Stores reaching the fs tier through the TieringOffloadingManager feed the
    backpressure detector the bytes they wrote: a fully new batch counts in
    full, a partially published one only its new blocks, and a batch already
    on disk is not a latency sample at all."""
    # Buffered I/O, so the small mock rows need no page alignment.
    monkeypatch.setattr(
        "vllm.v1.kv_offload.tiering.fs.manager.probe_o_direct", lambda _dir: False
    )
    spec = MagicMock()
    spec.config = make_offloading_config()
    spec.blocks_per_chunk = 1
    primary = CPUPrimaryTierOffloadingManager(
        num_chunks=8, mmap_region=_mock_mmap_region(8)
    )
    detector = EMABackpressureDetector(high_water_s=1.0, low_water_s=0.5)
    tier = FileSystemTierManager(
        offloading_spec=spec,
        parent_ctx=_parent_ctx(primary.get_kv_memoryview(), manager_lock),
        tier_type="fs",
        root_dir=str(tmp_path),
        backpressure_detector=detector,
    )
    manager = TieringOffloadingManager(
        lock=manager_lock, primary_tier=primary, secondary_tiers=[tier]
    )
    block_size = tier._block_size

    update_bytes: list[int] = []
    real_update = detector.update

    def recording_update(elapsed_s: float, num_bytes: int) -> None:
        update_bytes.append(num_bytes)
        real_update(elapsed_s, num_bytes)

    detector.update = recording_update  # type: ignore[method-assign]
    write_bytes: list[int] = []

    # Blocks another instance already published to the shared directory.
    for k in to_keys([3, 5, 6]):
        path = tier.file_mapper.get_file_name(k)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(bytes(block_size))

    try:
        manager.on_new_request(_CTX)
        trigger = StoreTrigger.ON_COMPUTE
        for keys in (to_keys([1, 2]), to_keys([3, 4]), to_keys([5, 6])):
            assert (
                manager.prepare_store(keys, positions_for(keys), _CTX, trigger=trigger)
                is not None
            )
            manager.complete_store(
                keys, positions_for(keys), _CTX, trigger=trigger
            )  # cascades to fs tier
            tier.drain_jobs()
            manager._process_finished_jobs()
            stats = manager.get_stats()
            assert stats is not None
            write_bytes.append(
                stats.data["data"][TieringOffloadingMetrics.WRITE_BYTES][("1:fs",)]
            )
    finally:
        tier.shutdown()

    assert update_bytes == [2 * block_size, block_size, 0]
    assert write_bytes == [2 * block_size, block_size, 0]
    # The store that wrote nothing contributes no latency sample.
    assert detector._completions == 2


def test_tiering_forwards_hints_and_schedule_end_to_primary(monkeypatch, manager_lock):
    from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
    from vllm.v1.kv_offload.cpu import retention as retention_module
    from vllm.v1.kv_offload.cpu.policies.factory import CachePolicyFactory
    from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy

    now = [100.0]
    monkeypatch.setattr(retention_module.time, "monotonic", lambda: now[0])
    retention_events: list[tuple[OffloadKey, bool]] = []

    class _SpyLRU(LRUCachePolicy):
        def on_retention_changed(self, key: OffloadKey, retained: bool) -> None:
            retention_events.append((key, retained))
            super().on_retention_changed(key, retained)

    monkeypatch.setitem(
        CachePolicyFactory._registry, "spy_lru_tiering", lambda: _SpyLRU
    )
    primary = CPUPrimaryTierOffloadingManager(
        num_chunks=2, mmap_region=_mock_mmap_region(2), cache_policy="spy_lru_tiering"
    )
    secondary = ExampleSecondaryTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        parent_ctx=_parent_ctx(primary.get_kv_memoryview(), manager_lock),
        tier_type="example",
    )
    manager = TieringOffloadingManager(
        lock=manager_lock, primary_tier=primary, secondary_tiers=[secondary]
    )
    k1, k2, k3, k4 = to_keys([1, 2, 3, 4])
    trigger = StoreTrigger.ON_COMPUTE
    step = ScheduleEndContext(
        new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
    )

    def env(msg: str, kind: str, lid: str, ttl_s: float | None = None):
        payload: dict[str, object] = {"lease_id": lid}
        if ttl_s is not None:
            payload["ttl_s"] = ttl_s
        return KvHintsEnvelope("0.1", msg, [KvHintAction("a1", kind, "1.0", payload)])

    def store(key, ctx):
        manager.on_new_request(ctx)
        out = manager.prepare_store([key], [16], ctx, trigger=trigger)
        assert out is not None
        if out.keys_to_store:
            manager.complete_store(out.keys_to_store, [16], ctx, trigger=trigger)
            secondary.drain_jobs()
        manager.on_request_finished(ctx)
        manager.on_schedule_end(step)
        return out.evicted_keys

    r1_hints = env("m1", "cpu.retain", "L1", 30.0)
    store(k1, ReqContext("r1", kv_hints=r1_hints))
    store(k2, ReqContext("r2"))
    assert store(k3, ReqContext("r3")) == [k2]

    # on_new_request forwards the release immediately.
    rel_env = env("m2", "cpu.release", "L1")
    r4 = ReqContext("r4", kv_hints=rel_env)
    assert store(k4, r4) == [k1]

    # on_schedule_end forwards TTL expiry to primary.
    r5 = ReqContext("r5", kv_hints=env("m3", "cpu.retain", "L2", 10.0))
    manager.on_new_request(r5)
    assert manager.lookup([k3], r5)[0] is LookupResult.HIT
    manager.prepare_load([k3], [16], r5)
    manager.complete_load([k3], r5)
    manager.on_request_finished(r5)
    assert retention_events[-1] == (k3, True)
    now[0] += 10.0
    manager.on_schedule_end(step)
    assert retention_events[-1] == (k3, False)
    secondary.shutdown()


def test_tiering_promotion_restores_lease(monkeypatch, manager_lock):
    from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
    from vllm.v1.kv_offload.cpu import retention as retention_module

    monkeypatch.setattr(retention_module.time, "monotonic", lambda: 100.0)
    trigger = StoreTrigger.ON_COMPUTE
    step = ScheduleEndContext(
        new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
    )

    def make_pair(num_chunks: int):
        primary = CPUPrimaryTierOffloadingManager(
            num_chunks=num_chunks, mmap_region=_mock_mmap_region(num_chunks)
        )
        sec = MetricsSecondaryTierManager(
            offloading_spec=_MOCK_OFFLOADING_SPEC,
            parent_ctx=_parent_ctx(primary.get_kv_memoryview(), manager_lock),
            tier_type="test_metrics",
        )
        return TieringOffloadingManager(
            lock=manager_lock, primary_tier=primary, secondary_tiers=[sec]
        ), sec

    def env(msg: str, actions):
        return KvHintsEnvelope("0.1", msg, actions)

    # Evict retained k1, then promote it back -> retains k1 over unretained k3.
    mgr, sec = make_pair(2)
    k1, k2, k3 = to_keys([1, 2, 3])
    for idx, (k, lid) in enumerate([(k1, "L1"), (k2, "L2"), (k3, "L3")]):
        ctx = ReqContext(
            f"r{idx}",
            kv_hints=env(
                f"m{idx}",
                [
                    KvHintAction(
                        "a", "cpu.retain", "1.0", {"lease_id": lid, "ttl_s": 60.0}
                    )
                ],
            ),
        )
        mgr.on_new_request(ctx)
        out = mgr.prepare_store([k], [16], ctx, trigger=trigger)
        assert out is not None
        mgr.complete_store(out.keys_to_store, [16], ctx, trigger=trigger)
        mgr.on_request_finished(ctx)
        sec.finished_jobs.extend(
            JobResult(job_id=j.job_id, success=True) for j in sec.submitted_stores
        )
        sec.submitted_stores.clear()
        mgr.on_schedule_end(step)

    rel = ReqContext(
        "rel",
        kv_hints=env(
            "mr",
            [
                KvHintAction("a1", "cpu.release", "1.0", {"lease_id": "L2"}),
                KvHintAction("a2", "cpu.release", "1.0", {"lease_id": "L3"}),
            ],
        ),
    )
    mgr.on_new_request(rel)
    mgr.on_request_finished(rel)

    sec.lookup_result = LookupResult.HIT
    promo = ReqContext("promo")
    mgr.on_new_request(promo)
    assert mgr.lookup([k1], promo)[0] is LookupResult.HIT_PENDING
    assert mgr.commit_hits([k1], [16], promo) is not None
    mgr.on_schedule_end(step)
    job = sec.submitted_loads.pop()
    assert job.materialize()
    sec.finished_jobs.append(JobResult(job_id=job.job_id, success=True))
    mgr.on_schedule_end(step)
    mgr.on_request_finished(promo)

    evict_ctx = ReqContext("evict")
    mgr.on_new_request(evict_ctx)
    out = mgr.prepare_store(to_keys([4]), [16], evict_ctx, trigger=trigger)
    assert out is not None and out.evicted_keys == [k3]
    mgr.complete_store(out.keys_to_store, [16], evict_ctx, trigger=trigger)
    mgr.on_schedule_end(step)
    sec.finished_jobs.extend(
        JobResult(job_id=j.job_id, success=True) for j in sec.submitted_stores
    )
    sec.submitted_stores.clear()
    mgr.on_schedule_end(step)

    # k1 is now older than k4, but the promotion restored its lease.
    out = mgr.prepare_store(to_keys([5]), [16], evict_ctx, trigger=trigger)
    assert out is not None and out.evicted_keys == to_keys([4])


def _make_hint_tiering(num_chunks: int):
    primary = CPUPrimaryTierOffloadingManager(
        num_chunks=num_chunks, mmap_region=_mock_mmap_region(num_chunks)
    )
    lock = threading.Lock()
    sec = MetricsSecondaryTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        parent_ctx=_parent_ctx(primary.get_kv_memoryview(), lock),
        tier_type="test_metrics",
    )
    return TieringOffloadingManager(
        lock=lock, primary_tier=primary, secondary_tiers=[sec]
    ), sec


def _invalidate_request_ctx(req_id: str) -> ReqContext:
    from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope

    action = KvHintAction("a", "cpu.invalidate", "1.0", {"scope": "request"})
    return ReqContext(
        req_id,
        kv_hints=KvHintsEnvelope("0.1", req_id, [action]),
    )


def test_shrinking_plan_drops_cancelled_promotion_positions():
    mgr, sec = _make_hint_tiering(2)
    head, tail = to_keys([1, 2])
    sec.lookup_result = LookupResult.HIT
    ctx = ReqContext("promotion")
    mgr.on_new_request(ctx)
    assert mgr.commit_hits([head, tail], [16, 32], ctx) is not None
    assert mgr.commit_hits([head], [16], ctx) is not None
    mgr.on_schedule_end(ScheduleEndContext((), (), ()))
    job = sec.submitted_loads.pop()
    assert job.materialize()
    assert list(job.keys) == [head]
    assert job.positions == {head: 16}


@pytest.mark.parametrize("policy", ["lru", "arc"])
@pytest.mark.parametrize(
    "tier_cls",
    [ExampleSecondaryTierManager, MetricsSecondaryTierManager],
    ids=["inline", "deferred"],
)
def test_concurrent_promotions_keep_resident_prefix(
    manager_lock, policy, tier_cls, request
):
    primary = CPUPrimaryTierOffloadingManager(
        num_chunks=3, mmap_region=None, cache_policy=policy
    )
    tier = tier_cls(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        parent_ctx=_parent_ctx(primary.get_kv_memoryview(), manager_lock),
        tier_type="example",
    )
    mgr = TieringOffloadingManager(manager_lock, primary, [tier])
    request.addfinalizer(mgr.shutdown)
    first, second = to_keys([3, 4])
    if isinstance(tier, ExampleSecondaryTierManager):
        tier.chunks.update({first: True, second: True})
    else:
        tier.lookup_result = LookupResult.HIT

    a, b = ReqContext("a"), ReqContext("b")
    mgr.on_new_request(a)
    mgr.on_new_request(b)
    resident = to_keys(range(3))
    assert primary.prepare_write(resident, {}, a) is not None
    primary.complete_write(resident, {}, a)
    assert mgr.commit_hits([first], [16], a) is not None
    assert mgr.commit_hits([resident[0], second], [16, 32], b) is not None
    step = ScheduleEndContext((), (), ())
    mgr.on_schedule_end(step)
    if isinstance(tier, MetricsSecondaryTierManager):
        for job in tier.submitted_loads:
            assert job.materialize()
            tier.finished_jobs.append(JobResult(job.job_id, success=True))
    mgr.on_schedule_end(step)

    assert primary.lookup([first], a) == [LookupResult.HIT]
    assert primary.lookup([resident[0], second], b) == [LookupResult.HIT] * 2


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_promotion_evicts_pending_resident_when_no_other_chunk_is_idle(
    manager_lock, policy, request
):
    primary = CPUPrimaryTierOffloadingManager(
        num_chunks=4, mmap_region=None, cache_policy=policy
    )
    tier = ExampleSecondaryTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        parent_ctx=_parent_ctx(primary.get_kv_memoryview(), manager_lock),
        tier_type="example",
    )
    mgr = TieringOffloadingManager(manager_lock, primary, [tier])
    request.addfinalizer(mgr.shutdown)
    first, second = to_keys([4, 5])
    tier.chunks.update({first: True, second: True})

    a, b, c = ReqContext("a"), ReqContext("b"), ReqContext("c")
    for ctx in (a, b, c):
        mgr.on_new_request(ctx)
    resident = to_keys(range(4))
    assert primary.prepare_write(resident, {}, a) is not None
    primary.complete_write(resident, {}, a)
    assert mgr.commit_hits([first], [16], a) is not None
    assert mgr.commit_hits([resident[0], second], [16, 32], b) is not None
    assert mgr.commit_hits(resident[1:], [16, 32, 48], c) is not None
    mgr.prepare_load(resident[1:], [16, 32, 48], c)
    for _ in range(2):
        mgr.on_schedule_end(ScheduleEndContext((), (), ()))

    assert primary.lookup([first], a) == [LookupResult.HIT]


def test_promotion_preserves_prefix_under_pressure():
    """A promotion must rank the tail for eviction before the head."""
    mgr, sec = _make_hint_tiering(2)
    step = ScheduleEndContext(
        new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
    )
    head, tail = to_keys([1, 2])
    sec.lookup_result = LookupResult.HIT
    ctx = ReqContext("promotion")
    mgr.on_new_request(ctx)
    assert mgr.lookup([head], ctx)[0] is LookupResult.HIT_PENDING
    assert mgr.lookup([tail], ctx)[0] is LookupResult.HIT_PENDING
    assert mgr.commit_hits([head, tail], [16, 32], ctx) is not None
    mgr.on_schedule_end(step)
    job = sec.submitted_loads.pop()
    assert job.materialize()
    sec.finished_jobs.append(JobResult(job_id=job.job_id, success=True))
    mgr.on_schedule_end(step)
    # Release the plan's pins so both promoted chunks are evictable.
    mgr.commit_hits((), (), ctx)

    new = ReqContext("new")
    mgr.on_new_request(new)
    out = mgr.prepare_store(to_keys([3]), [16], new, trigger=StoreTrigger.ON_COMPUTE)
    assert out is not None
    assert out.evicted_keys == [tail]


def test_tiering_lease_invalidate_keeps_the_storage_copy(
    deferred_tiering_manager, manager_lock
):
    """`cpu.invalidate` drops a lease's chunks from the CPU tier only."""
    create, primary, spec, _ = deferred_tiering_manager
    secondary = ExampleSecondaryTierManager(
        spec, _parent_ctx(primary.get_kv_memoryview(), manager_lock), "example"
    )
    manager = create(secondary)
    keys = to_keys([1])

    def request(req_id: str, action_type: str) -> ReqContext:
        action = KvHintAction("a", action_type, "1.0", {"lease_id": "session"})
        ctx = ReqContext(req_id, kv_hints=KvHintsEnvelope("0.1", req_id, [action]))
        manager.on_new_request(ctx)
        return ctx

    turn = request("turn", "cpu.retain")
    assert manager.prepare_store(keys, [16], turn, trigger=StoreTrigger.ON_COMPUTE)
    manager.complete_store(keys, [16], turn, trigger=StoreTrigger.ON_COMPUTE)
    secondary.drain_jobs()
    manager.on_schedule_end(ScheduleEndContext((), (), ()))
    manager.on_request_finished(turn)
    assert manager.primary_tier.lookup(keys, turn) == [LookupResult.HIT]

    end = request("end", "cpu.invalidate")
    assert manager.primary_tier.lookup(keys, end) == [LookupResult.MISS]
    # A session that comes back can still be promoted from storage.
    assert manager.lookup(keys, end) == [LookupResult.HIT_PENDING]


def test_tiering_request_invalidate_keeps_promoted_keys():
    mgr, sec = _make_hint_tiering(2)
    step = ScheduleEndContext(
        new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
    )
    trigger = StoreTrigger.ON_COMPUTE
    k1, k2 = to_keys([1, 2])
    sec.lookup_result = LookupResult.HIT
    req = _invalidate_request_ctx("r1")
    mgr.on_new_request(req)
    assert mgr.lookup([k1], req)[0] is LookupResult.HIT_PENDING
    assert mgr.commit_hits([k1], [16], req) is not None
    mgr.on_schedule_end(step)
    job = sec.submitted_loads.pop()
    assert job.materialize()
    assert job.positions == {k1: 16}
    sec.finished_jobs.append(JobResult(job_id=job.job_id, success=True))
    mgr.on_schedule_end(step)
    assert mgr.lookup([k1], req)[0] is LookupResult.HIT
    mgr.prepare_load([k1], [16], req)
    mgr.complete_load([k1], req)
    # The request also stores k2 from the GPU, which it drops on finish.
    out = mgr.prepare_store([k2], [32], req, trigger=trigger)
    assert out is not None and out.keys_to_store == [k2]
    mgr.complete_store([k2], [32], req, trigger=trigger)
    mgr.on_request_finished(req)

    other = ReqContext("r2")
    mgr.on_new_request(other)
    assert mgr.lookup([k1], other)[0] is LookupResult.HIT
    assert mgr.primary_tier.lookup([k2], other)[0] is LookupResult.MISS


def test_tiering_invalidated_store_is_neither_promoted_nor_cascaded():
    mgr, sec = _make_hint_tiering(2)
    step = ScheduleEndContext(
        new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
    )
    trigger = StoreTrigger.ON_COMPUTE
    (k1,) = to_keys([1])
    req = _invalidate_request_ctx("r1")
    mgr.on_new_request(req)
    out = mgr.prepare_store([k1], [16], req, trigger=trigger)
    assert out is not None and out.keys_to_store == [k1]
    # The request finishes while k1 is still being written.
    mgr.on_request_finished(req)

    sec.lookup_result = LookupResult.HIT
    other = ReqContext("r2")
    mgr.on_new_request(other)
    assert mgr.lookup([k1], other)[0] is LookupResult.MISS
    assert mgr.commit_hits([k1], [16], other) is None
    mgr.on_schedule_end(step)
    assert sec.submitted_loads == []

    mgr.complete_store([k1], [16], req, trigger=trigger)
    assert sec.submitted_stores == []


def test_invalidated_primary_chunk_not_treated_as_pending_promotion():
    """An invalidated primary chunk must not look HIT_PENDING in _lookup_primary."""
    mgr, sec = _make_hint_tiering(3)
    step = ScheduleEndContext(
        new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
    )
    trigger = StoreTrigger.ON_COMPUTE
    resident, k1 = to_keys([1, 2])

    # Populate an idle resident chunk in primary so we can test mixed waiting plans.
    seeder = ReqContext("seeder")
    mgr.primary_tier.on_new_request(seeder)
    assert (
        mgr.primary_tier.prepare_store([resident], [16], seeder, trigger=trigger)
        is not None
    )
    mgr.primary_tier.complete_store([resident], [16], seeder, trigger=trigger)
    mgr.primary_tier.on_request_finished(seeder)
    assert mgr.primary_tier.is_evictable(resident)

    # Queue a promotion for k1 (puts k1 in _inflight_promotion_keys) and let two
    # waiters commit [resident, k1], pinning resident on their pending plans.
    sec.lookup_result = LookupResult.HIT
    promoter, waiter, unscheduled_waiter, other, peer = (
        ReqContext("promoter"),
        ReqContext("waiter"),
        ReqContext("unscheduled_waiter"),
        ReqContext("other"),
        ReqContext("peer"),
    )
    for ctx in (promoter, waiter, unscheduled_waiter, other, peer):
        mgr.on_new_request(ctx)
    assert mgr.commit_hits([k1], [16], promoter) is not None
    for ctx in (waiter, unscheduled_waiter):
        plan = mgr.commit_hits([resident, k1], [16, 32], ctx)
        assert plan is not None and not plan.readable
    assert not mgr.primary_tier.is_evictable(resident)

    # A writer with request-scoped cpu.invalidate starts storing k1 and finishes
    # while the write is still pending, marking k1 invalidated in primary.
    writer = _invalidate_request_ctx("writer")
    mgr.on_new_request(writer)
    assert mgr.prepare_store([k1], [16], writer, trigger=trigger) is not None
    mgr.on_request_finished(writer)
    assert mgr.primary_tier.is_invalidated(k1)

    # New commit and pending_commit re-commit must reject k1; unscheduled_waiter
    # still holds resident until on_schedule_end clears its doomed plan.
    assert mgr.commit_hits([k1], [16], other) is None
    assert mgr.commit_hits([resident, k1], [16, 32], waiter) is None
    assert not mgr.primary_tier.is_evictable(resident)

    mgr.on_schedule_end(step)
    assert mgr.primary_tier.is_evictable(resident)

    claim = mgr._claim([k1], {}, peer, None, kind=JobKind.SERVE)
    assert claim.pending_keys == []
    assert claim.rejected_keys == [k1]


def test_commit_hits_skips_secondary_lookup_for_invalidated_primary_chunk(monkeypatch):
    """commit_hits stops before probing secondary tiers for an invalidated key."""
    mgr, sec = _make_hint_tiering(2)
    trigger = StoreTrigger.ON_COMPUTE
    k1, k2 = to_keys([1, 2])

    writer = _invalidate_request_ctx("writer")
    mgr.on_new_request(writer)
    assert mgr.prepare_store([k1], [16], writer, trigger=trigger) is not None
    mgr.on_request_finished(writer)
    assert mgr.primary_tier.is_invalidated(k1)

    probed: list[list[OffloadKey]] = []
    orig_lookup = sec.lookup

    def recording_lookup(keys, req_context):
        probed.append(list(keys))
        return orig_lookup(keys, req_context)

    sec.lookup_result = LookupResult.HIT
    monkeypatch.setattr(sec, "lookup", recording_lookup)

    other = ReqContext("other")
    mgr.on_new_request(other)
    assert mgr.commit_hits([k1, k2], [16, 32], other) is None
    assert probed == []


def _commit_waiting_plan(primary):
    mgr = TieringOffloadingManager(lock=threading.Lock(), primary_tier=primary)
    head = _invalidate_request_ctx("head")
    tail = ReqContext("tail")
    for ctx in (head, tail, _CTX):
        mgr.on_new_request(ctx)
    trigger = StoreTrigger.ON_COMPUTE
    keys = to_keys([1, 2, 3])
    positions = [16, 32, 48]
    assert mgr.prepare_store(keys[:1], positions[:1], head, trigger=trigger)
    mgr.complete_store(keys[:1], positions[:1], head, trigger=trigger)
    assert mgr.prepare_store(keys[1:], positions[1:], tail, trigger=trigger)
    plan = mgr.commit_hits(keys, positions, _CTX)
    assert plan is not None and not plan.readable
    return mgr, head, tail, keys, positions, plan


def test_recommit_checks_only_pending_writes():
    class RecordingPrimary(CPUPrimaryTierOffloadingManager):
        def lookup(self, keys, req_context, *, record_sync=True):
            checked.append(list(keys))
            return super().lookup(keys, req_context, record_sync=record_sync)

    checked = []
    primary = RecordingPrimary(num_chunks=3, mmap_region=None)
    mgr, _, _, keys, positions, plan = _commit_waiting_plan(primary)

    checked.clear()
    assert mgr.commit_hits(list(keys), positions, _CTX) == plan
    assert checked == [keys[1:]]
    with pytest.raises(ValueError):
        mgr.commit_hits(keys, positions[:-1], _CTX)


@pytest.mark.parametrize("outcome", ["ready", "failed", "invalidated"])
def test_recommit_follows_pending_write_outcome(outcome):
    primary = CPUPrimaryTierOffloadingManager(num_chunks=3, mmap_region=None)
    mgr, head, tail, keys, positions, plan = _commit_waiting_plan(primary)
    trigger = StoreTrigger.ON_COMPUTE

    mgr.complete_store(keys[1:2], positions[1:2], tail, trigger=trigger)
    assert mgr.commit_hits(keys, positions, _CTX) == plan
    ready = mgr.commit_hits(keys[:2], positions[:2], _CTX)
    assert ready is not None and ready.readable and len(ready.sources) == 2
    assert mgr.commit_hits(keys, positions, _CTX) == plan
    if outcome == "invalidated":
        mgr.on_request_finished(head)
    else:
        mgr.complete_store(
            keys[2:], positions[2:], tail, trigger=trigger, success=outcome == "ready"
        )
    result = mgr.commit_hits(keys, positions, _CTX)
    if outcome == "ready":
        assert result is not None and result.readable
        assert mgr.commit_hits(keys, positions, _CTX) == result
    else:
        assert result is None
        assert primary.is_evictable(keys[1])


def test_tiering_committed_load_reads_chunk_invalidated_after_commit():
    mgr, sec = _make_hint_tiering(2)
    step = ScheduleEndContext(
        new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
    )
    trigger = StoreTrigger.ON_COMPUTE
    (k1,) = to_keys([1])
    writer = _invalidate_request_ctx("r1")
    mgr.on_new_request(writer)
    out = mgr.prepare_store([k1], [16], writer, trigger=trigger)
    assert out is not None and out.keys_to_store == [k1]
    mgr.complete_store([k1], [16], writer, trigger=trigger)
    sec.finished_jobs.extend(
        JobResult(job_id=j.job_id, success=True) for j in sec.submitted_stores
    )
    sec.submitted_stores.clear()
    mgr.on_schedule_end(step)

    reader = ReqContext("r2")
    mgr.on_new_request(reader)
    assert mgr.lookup([k1], reader)[0] is LookupResult.HIT
    assert mgr.commit_hits([k1], [16], reader) is not None
    # Only the reader's commit pin holds k1 when the writer drops it.
    mgr.on_request_finished(writer)
    assert mgr.primary_tier.is_invalidated(k1)

    mgr.prepare_load([k1], [16], reader)
    mgr.complete_load([k1], reader)
    assert not mgr.primary_tier.is_invalidated(k1)


# ---------------------------------------------------------------------------
# FS-tier integration tests
# ---------------------------------------------------------------------------


class TestTieringOffloadingManagerWithFsTier:
    """Integration tests for TieringOffloadingManager backed by a real FS tier."""

    @staticmethod
    def _aligned_mock_mmap_region(num_chunks: int):
        """Mock region of page-aligned whole pages, so the fs tier's O_DIRECT
        loads work on any filesystem (tmpfs, ext4, overlayfs)."""
        page = mmap.PAGESIZE
        tensor = torch.zeros(num_chunks * page + page, dtype=torch.uint8)
        shift = page - (tensor.data_ptr() % page)
        view = memoryview(
            tensor[shift : shift + num_chunks * page].numpy().reshape(num_chunks, page)
        )
        mock = MagicMock()
        mock.create_kv_memoryview.return_value = view
        return mock

    @staticmethod
    def _make_fs_tier(
        mmap_region, root_dir: str, lock: threading.Lock
    ) -> FileSystemTierManager:
        """Construct a FileSystemTierManager wired to the given mmap region."""
        offloading_spec = MagicMock()
        offloading_spec.blocks_per_chunk = 1
        offloading_spec.kv_events_config = OffloadingKVEventsConfig(
            enable_kv_cache_events=False,
            self_describing_kv_events=False,
        )
        offloading_spec.config = OffloadingConfig(
            groups=(),
            worker_kv_bytes_per_block=0,
            enable_kv_cache_events=False,
            extra_config={},
            engine_id="test-engine",
            model=OffloadingModelConfig(name="test-model", dtype="float32"),
            cache=OffloadingCacheConfig(
                tokens_per_hash=16, blocks_per_chunk=1, hash_algo=TEST_HASH_ALGO
            ),
            parallel=OffloadingParallelConfig(
                rank=0,
                world_size=1,
                local_world_size=1,
                tp_size=1,
                pp_size=1,
                pcp_size=1,
                dcp_size=1,
                data_parallel_index=0,
                data_parallel_size=1,
                data_parallel_rank_local=None,
                is_parallelism_agnostic=True,
            ),
            kv_cache_layout="LBNHC",
        )
        return FileSystemTierManager(
            offloading_spec=offloading_spec,
            parent_ctx=ParentContext(lock, mmap_region.create_kv_memoryview()),
            tier_type="fs",
            root_dir=root_dir,
            n_read_threads=4,
            n_write_threads=4,
        )

    @pytest.fixture
    def fs_manager_setup(self, tmp_path, manager_lock):
        """Real FileSystemTierManager inside TieringOffloadingManager on a tmp disk."""
        # Whole-page blocks keep the tier's O_DIRECT path usable on any
        # filesystem (tmpfs, ext4, overlayfs).
        n_chunks = 8
        mmap = self._aligned_mock_mmap_region(n_chunks)
        primary_tier = CPUPrimaryTierOffloadingManager(
            num_chunks=n_chunks, mmap_region=mmap
        )
        fs_tier = self._make_fs_tier(mmap, str(tmp_path), manager_lock)
        manager = TieringOffloadingManager(
            primary_tier=primary_tier,
            secondary_tiers=[fs_tier],
            lock=manager_lock,
        )
        self.exit_on_failure = False
        yield manager, primary_tier, fs_tier
        if self.exit_on_failure:
            fs_tier._lookup_manager.shutdown()
        else:
            manager.reset_cache()
            fs_tier.shutdown()

    @staticmethod
    def _wait_lookup_workers(
        *fs_tiers: FileSystemTierManager, timeout: float = 2.0
    ) -> None:
        """Block until the lookup worker thread has delivered results for all
        in-flight probes.
        """
        deadline = time.monotonic() + timeout
        for tier in fs_tiers:
            while time.monotonic() < deadline:
                if not tier._lookup_manager._pending_results.empty():
                    break
                time.sleep(0.005)
            else:
                raise TimeoutError(
                    f"Lookup worker did not produce results within {timeout}s"
                )

    def _wait_fs_tier(
        self, manager: TieringOffloadingManager, *fs_tiers: FileSystemTierManager
    ) -> None:
        ctx = ScheduleEndContext(
            new_req_ids=[], preempted_req_ids=(), live_plan_req_ids=()
        )
        manager.on_schedule_end(ctx)  # flush pending lookups to thread pool
        for tier in fs_tiers:
            pool = tier._pool
            with pool._idle:
                if pool._idle.wait_for(lambda: pool._inflight_jobs == 0, timeout=5):  # noqa: B023
                    continue
            # Teardown must not join a worker that failed to finish.
            self.exit_on_failure = True
            pool.shutdown(wait=False)
            pytest.fail(
                f"FS tier {tier.file_mapper.base_path} still had "
                f" in-flight jobs after 5s"
            )

    @staticmethod
    def _write_keys_to_fs(fs_tier: FileSystemTierManager, keys) -> None:
        """Create key files directly in the FS tier's backing directory, bypassing
        the store-job mechanism."""
        for k in keys:
            path = fs_tier.file_mapper.get_file_name(k)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(bytes(fs_tier.block_size_bytes))

    @staticmethod
    @contextmanager
    def _gate_fs_load_materialization(
        fs_tier, monkeypatch
    ) -> Generator[tuple[threading.Event, threading.Event]]:
        """Hold back every task of the fs tier's next load job: each task
        waits on the gate before running, so the job is in flight
        (wait_idle() blocks on it) while load_task has not reached
        materialize() yet. The second event is set once a worker has entered
        a gated task. The gate opens on exit or when the first event is set."""
        load_gate = threading.Event()
        worker_entered = threading.Event()
        real_enqueue_load = fs_tier._pool.enqueue_load

        def gated_enqueue_load(job_id, n_tasks, tasks):
            def with_gate(task):
                def run() -> None:
                    worker_entered.set()
                    load_gate.wait()
                    task()

                return run

            real_enqueue_load(job_id, n_tasks, [with_gate(t) for t in tasks])

        with monkeypatch.context() as patcher:
            patcher.setattr(fs_tier._pool, "enqueue_load", gated_enqueue_load)
            try:
                yield load_gate, worker_entered
            finally:
                load_gate.set()

    @staticmethod
    @contextmanager
    def _acquire_manager_lock(manager_lock):
        assert manager_lock.acquire(timeout=5), "Cannot acquire manager_lock"
        try:
            yield
        finally:
            manager_lock.release()

    @contextmanager
    def _safe_thread(self, target):
        error: BaseException | None = None

        def run():
            nonlocal error
            try:
                target()
            except BaseException as exc:
                error = exc

        t = threading.Thread(target=run, daemon=True)
        try:
            yield t
        finally:
            if t.is_alive():
                t.join(timeout=10)
                if t.is_alive():
                    self.exit_on_failure = True

        if error is not None:
            raise error

    def test_one_fs_tier_promotion(self, fs_manager_setup):
        """Store keys in FS, verify all lookups return HIT_PENDING, wait for
        promotion to finish (with a timeout), then verify all keys are loaded."""
        manager, _, fs_tier = fs_manager_setup
        keys = to_keys(range(4))
        self._write_keys_to_fs(fs_tier, keys)

        req_ctx = ReqContext(req_id="r1")
        manager.on_new_request(req_ctx)
        for k in keys:
            r = manager.lookup([k], req_ctx)[0]
            assert r == LookupResult.RETRY, "Lookups are submit now"

        manager.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=["r1"], preempted_req_ids=[], live_plan_req_ids=()
            )
        )
        self._wait_lookup_workers(fs_tier)

        for k in keys:
            r = manager.lookup([k], req_ctx)[0]
            assert r == LookupResult.HIT_PENDING
        assert manager.commit_hits(keys, positions_for(keys), req_ctx) is not None

        self._wait_fs_tier(manager, fs_tier)

        for k in keys:
            r = manager.lookup([k], req_ctx)[0]
            assert r == LookupResult.HIT, (
                f"key {k!r} expected HIT after promotion, got {r!r}"
            )

    def test_two_fs_tier_promotions_different_keys(self, tmp_path, manager_lock):
        """Two FS tiers each hold different keys; promotions go to correct tier."""
        mmap = self._aligned_mock_mmap_region(8)
        primary_tier = CPUPrimaryTierOffloadingManager(num_chunks=8, mmap_region=mmap)
        path0, path1 = tmp_path / "tier0", tmp_path / "tier1"
        path0.mkdir()
        path1.mkdir()

        fs_tier0 = self._make_fs_tier(mmap, str(path0), manager_lock)
        fs_tier1 = self._make_fs_tier(mmap, str(path1), manager_lock)
        manager = TieringOffloadingManager(
            primary_tier=primary_tier,
            secondary_tiers=[fs_tier0, fs_tier1],
            lock=manager_lock,
        )

        keys0 = to_keys(range(2))
        keys1 = to_keys(range(2, 4))
        keys = keys0 + keys1
        self._write_keys_to_fs(fs_tier0, keys0)
        self._write_keys_to_fs(fs_tier1, keys1)

        req_ctx = ReqContext(req_id="r2")
        manager.on_new_request(req_ctx)
        for k in keys:
            assert manager.lookup([k], req_ctx)[0] == LookupResult.RETRY, (
                "Lookups submit now"
            )

        manager.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=["r2"], preempted_req_ids=[], live_plan_req_ids=()
            )
        )
        self._wait_lookup_workers(fs_tier0)
        self._wait_lookup_workers(fs_tier1)

        for k in keys:
            assert manager.lookup([k], req_ctx)[0] == LookupResult.HIT_PENDING
        # Promotions initiate here.
        assert manager.commit_hits(keys, positions_for(keys), req_ctx) is not None

        self._wait_fs_tier(manager, fs_tier0, fs_tier1)

        for k in keys:
            assert manager.lookup([k], req_ctx)[0] == LookupResult.HIT

        manager._metrics.assert_idle()

        fs_tier0.shutdown()
        fs_tier1.shutdown()

    def test_finished_request_cancels_submitted_fs_promotion(
        self, fs_manager_setup, monkeypatch
    ):
        """Test FSTier promotion job cancellation."""
        manager, primary_tier, fs_tier = fs_manager_setup
        req1_chunk, req2_chunk = to_keys([1, 2])
        self._write_keys_to_fs(fs_tier, [req1_chunk, req2_chunk])

        req1_ctx = ReqContext(req_id="req1")
        manager.on_new_request(req1_ctx)
        req2_ctx = ReqContext(req_id="req2")
        manager.on_new_request(req2_ctx)
        assert manager.lookup([req1_chunk], req1_ctx)[0] is LookupResult.RETRY
        assert manager.lookup([req2_chunk], req2_ctx)[0] is LookupResult.RETRY

        manager.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=["req1", "req2"], preempted_req_ids=[], live_plan_req_ids=()
            )
        )
        self._wait_lookup_workers(fs_tier)

        with self._gate_fs_load_materialization(fs_tier, monkeypatch):
            # req1's chunk is submitted for promotion below.
            assert manager.lookup([req1_chunk], req1_ctx)[0] is LookupResult.HIT_PENDING
            assert manager.commit_hits([req1_chunk], [16], req1_ctx) is not None
            manager.on_schedule_end(
                ScheduleEndContext(
                    new_req_ids=[], preempted_req_ids=[], live_plan_req_ids=()
                )
            )
            # req2's chunk enters pending_load_submissions
            assert manager.lookup([req2_chunk], req2_ctx)[0] is LookupResult.HIT_PENDING
            assert manager.commit_hits([req2_chunk], [16], req2_ctx) is not None

            # finalize both requests
            manager.on_request_finished(req1_ctx)
            manager.on_request_finished(req2_ctx)

            # req2's queued promotion is dropped outright.
            assert not manager._pending_load_submissions

        self._wait_fs_tier(manager, fs_tier)
        manager.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=[], preempted_req_ids=[], live_plan_req_ids=()
            )
        )

        assert count_hits(primary_tier, [req1_chunk]) == 0
        assert not manager._inflight_promotion_keys
        assert not manager._jobs
        assert not manager.has_pending_work()
        manager._metrics.assert_idle()

    def test_reset_cache_with_unmaterialized_fs_promotion(
        self, fs_manager_setup, monkeypatch
    ):
        """A reset arriving while an FS promotion is queued but not yet
        materialized must complete.
        """
        manager, _, fs_tier = fs_manager_setup
        keys = to_keys(range(2))
        self._write_keys_to_fs(fs_tier, keys)

        req_ctx = ReqContext(req_id="r1")
        manager.on_new_request(req_ctx)
        for k in keys:
            assert manager.lookup([k], req_ctx)[0] is LookupResult.RETRY
        manager.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=["r1"], preempted_req_ids=[], live_plan_req_ids=()
            )
        )
        self._wait_lookup_workers(fs_tier)

        with (
            self._safe_thread(manager.reset_cache) as reset_thread,
            self._gate_fs_load_materialization(fs_tier, monkeypatch) as (
                load_gate,
                worker_entered,
            ),
        ):
            for k in keys:
                assert manager.lookup([k], req_ctx)[0] is LookupResult.HIT_PENDING
            assert manager.commit_hits(keys, [16, 32], req_ctx) is not None
            # Flush the pending promotion into the fs tier's thread pool.
            manager.on_schedule_end(
                ScheduleEndContext(
                    new_req_ids=[], preempted_req_ids=[], live_plan_req_ids=()
                )
            )

            # Wait until at least one fs workers reach the task.
            assert worker_entered.wait(timeout=10)

            # The connector scheduler holds the manager lock across reset_cache().
            with self._acquire_manager_lock(fs_tier.manager_lock):
                reset_thread.start()
                # Release the gate manually: the promotion should complete and
                # let the reset_cache finish.
                load_gate.set()
                reset_thread.join(timeout=5)
                assert not reset_thread.is_alive(), (
                    "reset_cache() deadlocked: drain_jobs() waits for an FS load "
                    "whose materialize() needs the manager lock the reset holds"
                )

    def test_shutdown_with_unmaterialized_fs_promotion(
        self, tmp_path, manager_lock, monkeypatch
    ):
        """shutdown() must complete while a load worker is blocked on the
        manager lock: TieringOffloadingManager.shutdown() holds that lock
        across tier teardown when the tier-poll thread fails to exit, and the
        FS pool join would otherwise wait forever on a worker looping in
        _materialize_under_lock().
        """
        mmap = self._aligned_mock_mmap_region(8)
        primary_tier = CPUPrimaryTierOffloadingManager(num_chunks=8, mmap_region=mmap)
        fs_tier = self._make_fs_tier(mmap, str(tmp_path), manager_lock)
        manager = TieringOffloadingManager(
            primary_tier=primary_tier,
            secondary_tiers=[fs_tier],
            lock=manager_lock,
        )

        keys = to_keys(range(2))
        self._write_keys_to_fs(fs_tier, keys)
        req_ctx = ReqContext(req_id="r1")
        manager.on_new_request(req_ctx)
        for k in keys:
            assert manager.lookup([k], req_ctx)[0] is LookupResult.RETRY
        manager.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=["r1"], preempted_req_ids=[], live_plan_req_ids=()
            )
        )
        self._wait_lookup_workers(fs_tier)

        with (
            self._safe_thread(fs_tier.shutdown) as shutdown_thread,
            self._gate_fs_load_materialization(fs_tier, monkeypatch) as (
                load_gate,
                worker_entered,
            ),
        ):
            for k in keys:
                assert manager.lookup([k], req_ctx)[0] is LookupResult.HIT_PENDING
            assert manager.commit_hits(keys, [16, 32], req_ctx) is not None
            # Flush the pending promotion into the fs tier's thread pool.
            manager.on_schedule_end(
                ScheduleEndContext(
                    new_req_ids=[], preempted_req_ids=[], live_plan_req_ids=()
                )
            )

            # Wait until the fs workers reach the task.
            assert worker_entered.wait(timeout=10)

            with self._acquire_manager_lock(fs_tier.manager_lock):
                shutdown_thread.start()
                # Release the gate manually: the worker proceeds to
                # finish / abort promotion and lets the shutdown complete.
                load_gate.set()
                shutdown_thread.join(timeout=5)
                assert not shutdown_thread.is_alive(), (
                    "fs shutdown deadlocked: pool join waits for a load worker "
                    "looping on the manager lock the shutdown holds"
                )


def test_secondary_lookup_recompute_vs_load_crossover(manager_lock):
    """Cost-aware secondary lookup gate skips slow secondary lookups when GPU
    recompute is faster, and TieringOffloadingSpec accepts the new keys."""
    primary = CPUPrimaryTierOffloadingManager(num_chunks=4, mmap_region=None)
    spec = TieringOffloadingSpec(
        make_offloading_config(
            extra_config={
                "cpu_bytes_to_use": 1 << 20,
                "secondary_min_load_tokens": 2048,
                "recompute_ms_per_1k_tokens": 40.0,
                "h2d_ms_per_1k_tokens": 2.0,
                "secondary_latency_ema_alpha": 1.0,
                "secondary_latency_decay_s": 1.0,
            }
        )
    )
    assert spec.secondary_min_load_tokens == 2048
    assert spec.recompute_ms_per_1k_tokens == 40.0

    parent_ctx = _parent_ctx(primary.get_kv_memoryview(), manager_lock)

    class CountingSecondary(MetricsSecondaryTierManager):
        def __init__(self):
            super().__init__(spec, parent_ctx, "disk")
            self.calls = 0
            self.lookup_result = LookupResult.HIT

        def lookup(self, keys, req_context):
            self.calls += 1
            return [self.lookup_result] * len(keys)

    sec = CountingSecondary()
    manager = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=primary,
        secondary_tiers=[sec],
        secondary_min_load_tokens=2048,
        recompute_ms_per_1k_tokens=40.0,
        h2d_ms_per_1k_tokens=2.0,
        secondary_latency_ema_alpha=1.0,
        secondary_latency_decay_s=1.0,
    )
    try:
        key = to_keys([1])
        # 1) Static floor: rem=1024 < 2048 -> skip secondary lookup.
        short_ctx = ReqContext(
            req_id="short", num_prompt_tokens=1024, num_computed_tokens=0
        )
        manager.on_new_request(short_ctx)
        assert manager.lookup(key, short_ctx) == [LookupResult.MISS]
        assert sec.calls == 0

        # 2) Above static floor with zero EMA -> allow secondary lookup.
        med_ctx = ReqContext(
            req_id="med", num_prompt_tokens=3000, num_computed_tokens=0
        )
        manager.on_new_request(med_ctx)
        assert manager.lookup(key, med_ctx) == [LookupResult.HIT_PENDING]
        assert sec.calls == 1

        # 3) Token-normalized promotion EMA: a 20k-token promotion taking
        # 354 ms (~17.7 ms / 1k) must NOT cause a subsequent 4k request
        # (net recompute = 4 * 38 = 152 ms vs est promo = 4 * 17.7 = 70.8 ms)
        # to skip the tier.
        now = time.monotonic()
        manager._observe_secondary_promo_latency(0, 0.354, 20000, now)
        fast_4k_ctx = ReqContext(
            req_id="fast_4k", num_prompt_tokens=4000, num_computed_tokens=0
        )
        manager.on_new_request(fast_4k_ctx)
        assert manager.lookup(key, fast_4k_ctx) == [LookupResult.HIT_PENDING]
        assert sec.calls == 2

        # Tiny 64-token tail read (15 ms) is floored at 1k tokens so fixed
        # open/seek latency cannot extrapolate into an artificially high rate.
        manager._observe_secondary_promo_latency(0, 0.015, 64, now)
        fast_4k_2_ctx = ReqContext(
            req_id="fast_4k_2", num_prompt_tokens=4000, num_computed_tokens=0
        )
        manager.on_new_request(fast_4k_2_ctx)
        assert manager.lookup(key, fast_4k_2_ctx) == [LookupResult.HIT_PENDING]
        assert sec.calls == 3

        # 4) Fixed lookup overhead + per-token promotion rate crossover:
        # lookup=200 ms + promo=17.7 ms/1k -> 4k est=270.8 ms > 152 ms (skip),
        # while 12k est=412.4 ms < 456 ms (allow).
        manager._observe_secondary_lookup_latency(0, 0.200, now)
        manager._observe_secondary_promo_latency(0, 0.354, 20000, now)

        mid_ctx = ReqContext(
            req_id="mid", num_prompt_tokens=4000, num_computed_tokens=0
        )
        manager.on_new_request(mid_ctx)
        assert manager.lookup(key, mid_ctx) == [LookupResult.MISS]
        assert sec.calls == 3

        long_ctx = ReqContext(
            req_id="long", num_prompt_tokens=12000, num_computed_tokens=0
        )
        manager.on_new_request(long_ctx)
        assert manager.lookup(key, long_ctx) == [LookupResult.HIT_PENDING]
        assert sec.calls == 4

        # 5) Congested promotion rate (20k taking 2.5 s -> 125 ms/1k > 38 ms/1k)
        # skips even long requests until the EMA decays during idle.
        manager._observe_secondary_promo_latency(0, 2.500, 20000, now)
        congested_ctx = ReqContext(
            req_id="congested", num_prompt_tokens=12000, num_computed_tokens=0
        )
        manager.on_new_request(congested_ctx)
        assert manager.lookup(key, congested_ctx) == [LookupResult.MISS]
        assert sec.calls == 4

        # 6) After EMA decays during idle, 4k tokens is allowed again.
        manager._tier_lookup_updated_at[0] = now - 10.0
        manager._tier_promo_updated_at[0] = now - 10.0
        mid2_ctx = ReqContext(
            req_id="mid2", num_prompt_tokens=4000, num_computed_tokens=0
        )
        manager.on_new_request(mid2_ctx)
        assert manager.lookup(key, mid2_ctx) == [LookupResult.HIT_PENDING]
        assert sec.calls == 5
    finally:
        manager.shutdown()


def test_secondary_store_paused_during_active_promotions(manager_lock):
    """Best-effort cascade stores defer while promotions are active or within
    secondary_store_pause_after_read_s, retry once reads clear, and flush via
    the 2x anti-starvation cap under steady continuous reads."""
    primary = CPUPrimaryTierOffloadingManager(num_chunks=16, mmap_region=None)
    spec = TieringOffloadingSpec(
        make_offloading_config(
            extra_config={
                "cpu_bytes_to_use": 1 << 20,
                "secondary_store_pause_after_read_s": 2.0,
            }
        )
    )
    assert spec.secondary_store_pause_after_read_s == 2.0
    parent_ctx = _parent_ctx(primary.get_kv_memoryview(), manager_lock)

    class TrackingSecondary(MetricsSecondaryTierManager):
        def __init__(self):
            super().__init__(spec, parent_ctx, "disk")
            self.finished_req_ids: list[str] = []

        def on_request_finished(self, req_context: ReqContext) -> None:
            self.finished_req_ids.append(req_context.req_id)

    sec = TrackingSecondary()
    manager = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=primary,
        secondary_tiers=[sec],
        secondary_store_pause_after_read_s=2.0,
        group_tokens_per_chunk=(1024,),
    )
    try:
        # 1) Cold-only seeding (no promotions yet): stores submit immediately.
        k_cold = to_keys([10])
        cold_ctx = ReqContext(req_id="cold0")
        manager.on_new_request(cold_ctx)
        assert (
            manager.prepare_store(
                k_cold, [1024], cold_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        manager.complete_store(
            k_cold, [1024], cold_ctx, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        assert len(sec.submitted_stores) == 1
        sec.finished_jobs.append(
            JobResult(job_id=sec.submitted_stores[0].job_id, success=True)
        )
        manager._process_finished_jobs()
        manager.on_request_finished(cold_ctx)

        # 2) Active promotion defers new cascade stores instead of dropping them.
        k_read = to_keys([1])
        sec.lookup_result = LookupResult.HIT
        read_ctx = ReqContext(req_id="reader1")
        manager.on_new_request(read_ctx)
        assert manager.lookup(k_read, read_ctx) == [LookupResult.HIT_PENDING]
        assert manager.commit_hits(k_read, [1024], read_ctx) is not None

        manager.on_schedule_end(ScheduleEndContext((), (), ()))
        assert len(sec.submitted_loads) == 1
        assert manager._tier_active_promotions[0] == 1

        # Complete a GPU->CPU store during active promotion: must defer, not drop.
        k_def = to_keys([20])
        def_ctx = ReqContext(req_id="writer_deferred")
        manager.on_new_request(def_ctx)
        assert (
            manager.prepare_store(
                k_def, [1024], def_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        manager.complete_store(
            k_def, [1024], def_ctx, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        assert len(sec.submitted_stores) == 1
        assert "writer_deferred" in manager._paused_cascades[0]
        assert manager.has_pending_work() is True

        # Finishing the writer holds off tier.on_request_finished until retry.
        manager.on_request_finished(def_ctx)
        assert "writer_deferred" not in sec.finished_req_ids

        # 3) Promotion completes -> still paused during the 2.0s holdoff window.
        promo_job = sec.submitted_loads[0]
        sec.finished_jobs.append(JobResult(job_id=promo_job.job_id, success=True))
        manager._process_finished_jobs()
        assert manager._tier_active_promotions[0] == 0
        manager.on_schedule_end(ScheduleEndContext((), (), ()))
        assert len(sec.submitted_stores) == 1
        assert "writer_deferred" in manager._paused_cascades[0]

        # 4) Once holdoff expires, the deferred cascade retries and submits,
        # then finalizes the finished request cleanly.
        manager._tier_last_promo_at[0] -= 3.0
        manager.on_schedule_end(ScheduleEndContext((), (), ()))
        assert len(sec.submitted_stores) == 2
        assert list(sec.submitted_stores[1].keys) == list(k_def)
        assert not manager._paused_cascades[0]
        assert "writer_deferred" in sec.finished_req_ids
        sec.finished_jobs.append(
            JobResult(job_id=sec.submitted_stores[1].job_id, success=True)
        )
        manager._process_finished_jobs()

        # 5) Anti-starvation under steady continuous reads (< holdoff apart):
        # even while promotions remain active / within holdoff, once the 2x
        # continuous pause cap elapses (4.0s), deferred stores flush so new
        # blocks still reach the secondary tier.
        manager._tier_last_promo_at[0] = time.monotonic()
        k_steady = to_keys([30])
        steady_ctx = ReqContext(req_id="writer_steady")
        manager.on_new_request(steady_ctx)
        assert (
            manager.prepare_store(
                k_steady, [1024], steady_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        manager.complete_store(
            k_steady,
            [1024],
            steady_ctx,
            trigger=StoreTrigger.ON_COMPUTE,
            success=True,
        )
        assert len(sec.submitted_stores) == 2
        assert "writer_steady" in manager._paused_cascades[0]

        # Simulate steady reads keeping _tier_last_promo_at fresh while 4.1s
        # have elapsed since the first store was paused.
        assert manager._tier_store_pause_started_at[0] is not None
        manager._tier_store_pause_started_at[0] -= 4.1
        manager._tier_last_promo_at[0] = time.monotonic()
        manager.on_schedule_end(ScheduleEndContext((), (), ()))
        assert len(sec.submitted_stores) == 3
        assert list(sec.submitted_stores[2].keys) == list(k_steady)
        assert not manager._paused_cascades[0]
        assert manager._tier_store_pause_started_at[0] is None
    finally:
        manager.shutdown()


def test_promotion_latency_normalization_and_paused_eviction(manager_lock):
    """_complete_promotion normalizes latency by tokens loaded (without
    double-counting multi-group keys), and paused cascades cleanly skip keys
    evicted from primary before flush."""
    from vllm.v1.kv_offload.base import make_offload_key

    primary = CPUPrimaryTierOffloadingManager(num_chunks=2, mmap_region=None)
    spec = TieringOffloadingSpec(
        make_offloading_config(
            extra_config={
                "cpu_bytes_to_use": 1 << 20,
                "recompute_ms_per_1k_tokens": 40.0,
                "h2d_ms_per_1k_tokens": 2.0,
                "secondary_latency_ema_alpha": 1.0,
                "secondary_store_pause_after_read_s": 2.0,
            }
        )
    )
    parent_ctx = _parent_ctx(primary.get_kv_memoryview(), manager_lock)
    sec = MetricsSecondaryTierManager(spec, parent_ctx, "disk")
    manager = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=primary,
        secondary_tiers=[sec],
        recompute_ms_per_1k_tokens=40.0,
        h2d_ms_per_1k_tokens=2.0,
        secondary_latency_ema_alpha=1.0,
        secondary_store_pause_after_read_s=2.0,
        # Two KV cache groups each covering 10,000 tokens per chunk.
        group_tokens_per_chunk=(10000, 10000),
    )
    try:
        # Promote 1 chunk for group 0 + 1 chunk for group 1 (same 10k prompt
        # span) taking 200 ms -> normalized rate must be 20 ms/1k (NOT 10 ms/1k).
        k_g0 = make_offload_key(b"blk0", 0)
        k_g1 = make_offload_key(b"blk0", 1)
        sec.lookup_result = LookupResult.HIT
        rctx = ReqContext(req_id="promo_multi")
        manager.on_new_request(rctx)
        assert manager.lookup([k_g0, k_g1], rctx) == [
            LookupResult.HIT_PENDING,
            LookupResult.HIT_PENDING,
        ]
        assert manager.commit_hits([k_g0, k_g1], [10000, 10000], rctx) is not None
        manager.on_schedule_end(ScheduleEndContext((), (), ()))
        promo_job = sec.submitted_loads[0]
        # Materialize the job and finish it with an explicit 200 ms duration.
        assert promo_job.materialize() is True
        sec.finished_jobs.append(
            JobResult(
                job_id=promo_job.job_id,
                success=True,
                finished_at=promo_job.submit_time + 0.200,
            )
        )
        manager._process_finished_jobs()
        assert manager._tier_promo_s_per_1k_ema[0] == pytest.approx(0.020, rel=1e-3)
        manager.on_request_finished(rctx)

        # Now pause a cascade store during the holdoff window, then evict its
        # key from the 2-chunk primary tier before the holdoff expires.
        k_evict = to_keys([100])
        w1 = ReqContext(req_id="w_evict")
        manager.on_new_request(w1)
        assert (
            manager.prepare_store(k_evict, [10000], w1, trigger=StoreTrigger.ON_COMPUTE)
            is not None
        )
        manager.complete_store(
            k_evict, [10000], w1, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        assert "w_evict" in manager._paused_cascades[0]
        manager.on_request_finished(w1)
        assert "w_evict" in manager._req_state

        # Fill primary tier (capacity=2) with two newer chunks so k_evict is evicted.
        for idx in (101, 102):
            w = ReqContext(req_id=f"fill_{idx}")
            manager.on_new_request(w)
            k_fill = to_keys([idx])
            assert (
                manager.prepare_store(
                    k_fill, [10000], w, trigger=StoreTrigger.ON_COMPUTE
                )
                is not None
            )
            manager.complete_store(
                k_fill, [10000], w, trigger=StoreTrigger.ON_COMPUTE, success=True
            )
            manager.on_request_finished(w)
        assert primary.lookup(k_evict, w1) == [LookupResult.MISS]

        # Expire holdoff and flush: w_evict's evicted key is skipped cleanly
        # while the still-resident fill chunks store and w_evict finalizes.
        manager._tier_last_promo_at[0] -= 3.0
        manager.on_schedule_end(ScheduleEndContext((), (), ()))
        assert "w_evict" not in manager._req_state
        assert not manager._paused_cascades[0]
        stored_keys = [k for job in sec.submitted_stores for k in job.keys]
        assert k_evict[0] not in stored_keys
        assert to_keys([101])[0] in stored_keys
        assert to_keys([102])[0] in stored_keys
    finally:
        manager.shutdown()


def test_secondary_lookup_gate_subtracts_primary_hits(manager_lock):
    """Cost-aware lookup gating weighs secondary latency against the tokens
    that tier can still supply, excluding chunks already hit in primary."""
    primary = CPUPrimaryTierOffloadingManager(num_chunks=16, mmap_region=None)
    spec = TieringOffloadingSpec(
        make_offloading_config(
            extra_config={
                "cpu_bytes_to_use": 1 << 20,
                "recompute_ms_per_1k_tokens": 40.0,
                "h2d_ms_per_1k_tokens": 2.0,
                "secondary_latency_ema_alpha": 1.0,
                "secondary_latency_decay_s": 5.0,
            }
        )
    )
    parent_ctx = _parent_ctx(primary.get_kv_memoryview(), manager_lock)

    class CountingSecondary(MetricsSecondaryTierManager):
        def __init__(self):
            super().__init__(spec, parent_ctx, "disk")
            self.calls = 0
            self.lookup_result = LookupResult.HIT

        def lookup(self, keys, req_context):
            self.calls += 1
            return [self.lookup_result] * len(keys)

    sec = CountingSecondary()
    manager = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=primary,
        secondary_tiers=[sec],
        recompute_ms_per_1k_tokens=40.0,
        h2d_ms_per_1k_tokens=2.0,
        secondary_latency_ema_alpha=1.0,
        secondary_latency_decay_s=5.0,
        group_tokens_per_chunk=(1000,),
    )
    try:
        # Populate primary with 11 chunks (11k tokens) of a 12k prompt.
        all_keys = to_keys(list(range(1, 13)))
        seed_ctx = ReqContext(req_id="seed")
        manager.on_new_request(seed_ctx)
        assert (
            manager.prepare_store(
                all_keys[:11],
                [1000 * (i + 1) for i in range(11)],
                seed_ctx,
                trigger=StoreTrigger.ON_COMPUTE,
            )
            is not None
        )
        manager.complete_store(
            all_keys[:11],
            [1000 * (i + 1) for i in range(11)],
            seed_ctx,
            trigger=StoreTrigger.ON_COMPUTE,
            success=True,
        )
        manager.on_request_finished(seed_ctx)

        # Observe 200 ms secondary lookup overhead: worth it for 12k tokens
        # (12 * 38 = 456 ms > 200 ms), NOT worth it for only 1k remaining
        # (1 * 38 = 38 ms < 200 ms).
        now = time.monotonic()
        manager._observe_secondary_lookup_latency(0, 0.200, now)

        # 1) 11k already hit in primary -> only 1k left -> skip secondary.
        hit_ctx = ReqContext(
            req_id="mostly_primary", num_prompt_tokens=12000, num_computed_tokens=0
        )
        manager.on_new_request(hit_ctx)
        res = manager.lookup(all_keys, hit_ctx)
        assert res[:11] == [LookupResult.HIT] * 11
        assert res[11] is LookupResult.MISS
        assert sec.calls == 0

        # 2) Same 12k prompt length with 0 primary hits -> probe secondary.
        miss_keys = to_keys(list(range(101, 113)))
        miss_ctx = ReqContext(
            req_id="all_secondary", num_prompt_tokens=12000, num_computed_tokens=0
        )
        manager.on_new_request(miss_ctx)
        res2 = manager.lookup(miss_keys, miss_ctx)
        assert res2 == [LookupResult.HIT_PENDING] * 12
        assert sec.calls == 1

        # 3) Post-sample matched-token crossover in commit_hits(): if lookup
        # was allowed for a 12k prompt (0 primary hits) with floor=2048, a
        # partial 1k secondary hit is refused at commit_hits while a 3k
        # secondary hit commits and queues promotion.
        manager._secondary_min_load_tokens = 2048
        partial_1k = to_keys([201])
        p1_ctx = ReqContext(
            req_id="partial_1k", num_prompt_tokens=12000, num_computed_tokens=0
        )
        manager.on_new_request(p1_ctx)
        assert manager.commit_hits(partial_1k, [1000], p1_ctx) is None

        partial_3k = to_keys([201, 202, 203])
        p3_ctx = ReqContext(
            req_id="partial_3k", num_prompt_tokens=12000, num_computed_tokens=0
        )
        manager.on_new_request(p3_ctx)
        assert manager.commit_hits(partial_3k, [1000, 2000, 3000], p3_ctx) is not None
    finally:
        manager.shutdown()


def test_flush_pending_and_paused_cascades_same_request(manager_lock):
    """Flushing pending_cascade_keys while the same finished request also has
    keys in _paused_cascades submits both before on_request_finished and never
    raises KeyError."""
    primary = CPUPrimaryTierOffloadingManager(num_chunks=8, mmap_region=None)
    spec = TieringOffloadingSpec(
        make_offloading_config(
            extra_config={
                "cpu_bytes_to_use": 1 << 20,
                "secondary_store_pause_after_read_s": 2.0,
            }
        )
    )
    parent_ctx = _parent_ctx(primary.get_kv_memoryview(), manager_lock)

    class RequestLevelTrackingSecondary(MetricsSecondaryTierManager):
        def __init__(self):
            super().__init__(spec, parent_ctx, "disk")
            self.events_log: list[tuple[str, str, list[OffloadKey]]] = []

        def on_new_request(
            self, req_context: ReqContext
        ) -> SecondaryTierRequestContext:
            return SecondaryTierRequestContext(policy=OffloadPolicy.REQUEST_LEVEL)

        def submit_store(self, job_metadata):
            self.events_log.append(
                ("store", job_metadata.req_context.req_id, list(job_metadata.keys))
            )
            super().submit_store(job_metadata)

        def on_request_finished(self, req_context: ReqContext) -> None:
            self.events_log.append(("finish", req_context.req_id, []))

    sec = RequestLevelTrackingSecondary()
    manager = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=primary,
        secondary_tiers=[sec],
        secondary_store_pause_after_read_s=2.0,
    )
    try:
        # Activate read holdoff window.
        manager._tier_last_promo_at[0] = time.monotonic()

        # Request A starts storing k2 (leaving k2 HIT_PENDING in primary).
        k1, k2 = to_keys([1, 2])
        ctx_a = ReqContext(req_id="req_a")
        manager.on_new_request(ctx_a)
        assert (
            manager.prepare_store([k2], [32], ctx_a, trigger=StoreTrigger.ON_COMPUTE)
            is not None
        )

        # Request R stores k1 (parked in _paused_cascades due to read holdoff)
        # and also references k2 which is HIT_PENDING -> parked in
        # pending_cascade_keys.
        ctx_r = ReqContext(req_id="req_r")
        manager.on_new_request(ctx_r)
        assert (
            manager.prepare_store(
                [k1, k2], [16, 32], ctx_r, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        manager.complete_store(
            [k1], [16], ctx_r, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        assert "req_r" in manager._paused_cascades[0]
        assert manager._req_state["req_r"].pending_cascade_keys == [k2]

        # Finish R while k1 is paused and k2 is pending.
        manager.on_request_finished(ctx_r)
        assert "req_r" in manager._req_state
        assert not any(ev[0] == "finish" and ev[1] == "req_r" for ev in sec.events_log)

        # Complete A's primary write for k2, then expire the read holdoff so
        # _flush_pending_cascades hits _cascade_to_tier with the window open.
        manager.complete_store(
            [k2], [32], ctx_a, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        manager._tier_last_promo_at[0] -= 3.0

        # Must not raise KeyError; both k1 and k2 must store BEFORE finish.
        manager.on_schedule_end(ScheduleEndContext((), (), ()))
        assert "req_r" not in manager._req_state
        assert not manager._paused_cascades[0]

        r_events = [ev for ev in sec.events_log if ev[1] == "req_r"]
        assert [ev[0] for ev in r_events] == ["store", "store", "finish"]
        assert r_events[0][2] == [k1]
        assert r_events[1][2] == [k2]
    finally:
        manager.shutdown()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_secondary_lookup_gate_subtracts_only_contiguous_prefix(manager_lock):
    """Earlier-tier hits past a gap must not be subtracted from rem when
    gating a subsequent secondary tier."""
    primary = CPUPrimaryTierOffloadingManager(num_chunks=16, mmap_region=None)
    spec = TieringOffloadingSpec(
        make_offloading_config(
            extra_config={
                "cpu_bytes_to_use": 1 << 20,
                "secondary_min_load_tokens": 2000,
            }
        )
    )
    parent_ctx = _parent_ctx(primary.get_kv_memoryview(), manager_lock)

    class SetSecondary(MetricsSecondaryTierManager):
        def __init__(self, tier_type: str):
            super().__init__(spec, parent_ctx, tier_type)
            self.stored_keys: set[OffloadKey] = set()
            self.lookup_calls = 0

        def lookup(self, keys, req_context):
            self.lookup_calls += 1
            return [
                LookupResult.HIT if k in self.stored_keys else LookupResult.MISS
                for k in keys
            ]

    t0 = SetSecondary("tier0")
    t1 = SetSecondary("tier1")
    mgr = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=primary,
        secondary_tiers=[t0, t1],
        secondary_min_load_tokens=2000,
        group_tokens_per_chunk=(1000,),
    )
    keys = [make_offload_key(f"gap-k-{i}".encode(), 0) for i in range(12)]
    # Tier 0 holds 0 (1K) and 2..11 (10K), leaving a gap at chunk 1.
    # Tier 1 holds chunk 1.
    for i in range(12):
        if i != 1:
            t0.stored_keys.add(keys[i])
    t1.stored_keys.add(keys[1])

    ctx = ReqContext(
        req_id="req-gap",
        num_prompt_tokens=12000,
        num_computed_tokens=0,
    )
    mgr.on_new_request(ctx)
    res = mgr.lookup(keys, ctx)
    # Contiguous resolved prefix before tier 1 is only chunk 0 (1K), so
    # rem = 11K >= 2K and tier 1 is queried for chunk 1.
    assert res[1] is LookupResult.HIT_PENDING
    assert all(r is LookupResult.HIT_PENDING for r in res)
    assert t1.lookup_calls == 1

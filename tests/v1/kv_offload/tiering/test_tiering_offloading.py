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

import os
import threading
import uuid
from collections.abc import Iterable
from typing import cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from tests.v1.kv_offload.conftest import make_offloading_config
from tests.v1.kv_offload.tiering.test_obj_tier import MockNixlAgent, _make_tier
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
    _ConnectorMetricName,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    _parse_tier_filter,
)
from vllm.v1.kv_offload.base import (
    CompletedTransfer,
    Locality,
    LookupResult,
    Medium,
    OffloadingCounterMetadata,
    OffloadingEvent,
    OffloadingGaugeMetadata,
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
from vllm.v1.kv_offload.config import OffloadAccessMode
from vllm.v1.kv_offload.cpu import shared_offload_region as region_module
from vllm.v1.kv_offload.cpu.common import (
    CPULoadStoreSpec,
    CPUOffloadingInfo,
    CPUOffloadingMetrics,
)
from vllm.v1.kv_offload.tiering import spec as tiering_spec_module
from vllm.v1.kv_offload.tiering.backpressure import EMABackpressureDetector
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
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
    TieringOffloadingManager,
)
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec
from vllm.v1.metrics.cache_hit_source import CacheHitSource

_CTX = ReqContext(req_id="test")
_MOCK_OFFLOADING_SPEC = MagicMock()


def _mock_mmap_region(num_chunks: int, row_bytes: int = 16):
    """Create a mock SharedOffloadRegion for testing."""
    mock = MagicMock()
    view = memoryview(torch.zeros((num_chunks, row_bytes), dtype=torch.int8).numpy())
    mock.create_kv_memoryview.return_value = view
    return mock


@pytest.fixture
def deferred_tiering_manager(tmp_path):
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
    )
    primary = CPUPrimaryTierOffloadingManager(num_chunks=2, mmap_region=region)
    managers = []

    spec.async_init = True

    def create(*tiers):
        manager = TieringOffloadingManager(
            primary_tier=primary, secondary_tiers=list(tiers)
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
        offloading_spec=spec, primary_kv_view=primary.get_kv_memoryview()
    )
    ready = ExampleSecondaryTierManager(
        spec, primary.get_kv_memoryview(), "ready", access_mode="write"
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
                old_keys, old, trigger=StoreTrigger.ON_COMPUTE
            )
            assert output is not None and tuple(output.keys_to_store) == tuple(old_keys)
            assert not tier.is_ready()
        release.set()
        tier._finish_background_init()
        assert tier.is_ready()
        with manager.lock:
            manager.complete_store(old_keys, old, trigger=StoreTrigger.ON_COMPUTE)
            assert tier.lookup(old_keys[0], old) is LookupResult.MISS
            assert ready.lookup(old_keys[0], old) is LookupResult.HIT
            assert not agent._pending and not agent._stored_obj_keys
            manager.on_new_request(new)
            assert tier.lookup(new_keys[0], new) is LookupResult.RETRY
            output = manager.prepare_store(
                new_keys, new, trigger=StoreTrigger.ON_COMPUTE
            )
            assert output is not None and tuple(output.keys_to_store) == tuple(new_keys)
            manager.complete_store(new_keys, new, trigger=StoreTrigger.ON_COMPUTE)
            for _ in range(2):
                manager.on_schedule_end(
                    ScheduleEndContext(new_req_ids=(), preempted_req_ids=())
                )
            assert tier.lookup(new_keys[0], new) is LookupResult.HIT
            evicting_keys = to_keys([300, 400])
            output = manager.prepare_store(
                evicting_keys, new, trigger=StoreTrigger.ON_COMPUTE
            )
            assert output is not None
            assert tuple(output.keys_to_store) == tuple(evicting_keys)
            manager.complete_store(evicting_keys, new, trigger=StoreTrigger.ON_COMPUTE)
            manager.on_schedule_end(
                ScheduleEndContext(new_req_ids=(), preempted_req_ids=())
            )
            assert manager.lookup(new_keys[0], old) is LookupResult.MISS
            assert manager.lookup(new_keys[0], new) is LookupResult.HIT_PENDING
            for _ in range(2):
                manager.on_schedule_end(
                    ScheduleEndContext(new_req_ids=(), preempted_req_ids=())
                )
            assert manager.lookup(new_keys[0], new) is LookupResult.HIT
            manager.on_request_finished(old)
            manager.on_request_finished(new)
    finally:
        release.set()


def test_failed_deferred_tier_setup_preserves_cpu_stores(
    deferred_tiering_manager, monkeypatch
):
    create, primary, spec, _ = deferred_tiering_manager

    def fail_registration(*args, **kwargs):
        raise RuntimeError("secondary setup failed")

    monkeypatch.setattr(MockNixlAgent, "_register_memory", fail_registration)
    tier, _ = _make_tier(
        offloading_spec=spec, primary_kv_view=primary.get_kv_memoryview()
    )
    manager = create(tier)
    with manager.lock:
        manager.on_workers_ready()
    tier._finish_background_init()
    keys = to_keys([100])
    with manager.lock:
        manager.on_new_request(_CTX)
        output = manager.prepare_store(keys, _CTX, trigger=StoreTrigger.ON_COMPUTE)
        assert output is not None and tuple(output.keys_to_store) == tuple(keys)
        manager.complete_store(keys, _CTX, trigger=StoreTrigger.ON_COMPUTE)
        assert manager.lookup(keys[0], _CTX) is LookupResult.HIT
        assert not tier.is_ready()
        manager.on_request_finished(_CTX)


@pytest.mark.parametrize("ready_before_reset", [False, True])
def test_deferred_tier_promotion_waits_for_reset_flush(
    deferred_tiering_manager, ready_before_reset
):
    """A late tier cannot overwrite primary slots while old worker DMA drains."""
    create, primary, spec, _ = deferred_tiering_manager
    tier, _ = _make_tier(
        offloading_spec=spec, primary_kv_view=primary.get_kv_memoryview()
    )
    keys = to_keys([100])
    manager = create(tier)
    with manager.lock:
        manager.on_new_request(_CTX)
        output = manager.prepare_store(keys, _CTX, trigger=StoreTrigger.ON_COMPUTE)
        assert output is not None and list(output.keys_to_store) == keys
        manager.on_request_finished(_CTX)
        if not ready_before_reset:
            manager.reset_cache()
        manager.on_workers_ready()
    tier._finish_background_init()
    with manager.lock:
        seed = ReqContext(req_id="seed-object")
        assert tier.lookup(keys[0], seed) is LookupResult.RETRY
        tier.submit_store(
            TransferJob(0, keys, np.array([0], dtype=np.int32), False, seed)
        )
        assert list(tier.get_finished_jobs())[0].success
        if ready_before_reset:
            manager.reset_cache()
        assert _CTX.req_id not in manager._req_state
        new = ReqContext(req_id="after-reset")
        manager.on_new_request(new)
        assert manager.lookup(keys[0], new) is LookupResult.MISS
        assert primary.lookup(keys[0], new) is LookupResult.MISS
        manager.on_reset_flushed()
        assert manager.lookup(keys[0], new) is LookupResult.HIT_PENDING
        for _ in range(2):
            manager.on_schedule_end(
                ScheduleEndContext(new_req_ids=(), preempted_req_ids=())
            )
        assert manager.lookup(keys[0], new) is LookupResult.HIT
        manager.on_request_finished(new)
        tier.on_request_finished(seed)


def test_shutdown_before_workers_ready_cancels_registration(
    deferred_tiering_manager, monkeypatch
):
    create, primary, spec, region = deferred_tiering_manager
    started = threading.Event()
    monkeypatch.setattr(MockNixlAgent, "_register_memory", lambda *args: started.set())
    tier, _ = _make_tier(
        offloading_spec=spec, primary_kv_view=primary.get_kv_memoryview()
    )
    manager = create(tier)
    manager.shutdown()
    manager.on_workers_ready()
    assert not started.is_set()
    assert region.mmap_obj is None


def test_shutdown_preserves_primary_until_registration_finishes(
    deferred_tiering_manager, monkeypatch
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
        offloading_spec=spec, primary_kv_view=primary.get_kv_memoryview()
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
                with pytest.raises(TimeoutError, match="registration"):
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
        result = manager.lookup(key, _CTX)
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
                labelnames=("tier",),
            )
        }

    @classmethod
    def config_info_keys(cls, extra_config):
        return ("path",)

    def config_info(self):
        return {"path": f"/mnt/{self.tier_type}"}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stats: OffloadingConnectorStats | None = None
        self.lookup_result = LookupResult.MISS
        self.finished_jobs: list[JobResult] = []
        self.submitted_loads: list[TransferJob] = []
        self.submitted_stores: list[TransferJob] = []

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        return self.lookup_result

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

    def get_stats(self) -> OffloadingConnectorStats | None:
        stats = self.stats
        self.stats = None
        return stats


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
    assert metadata.labelnames == ("tier",)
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


def test_tiering_manager_aggregates_secondary_stats():
    mock_region = _mock_mmap_region(5)
    primary_tier = CPUPrimaryTierOffloadingManager(
        num_chunks=5, mmap_region=mock_region
    )
    secondary_tier = MetricsSecondaryTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        primary_kv_view=mock_region.create_kv_memoryview(),
        tier_type="test_metrics",
    )
    secondary_stats = OffloadingConnectorStats()
    secondary_stats.increase_counter(
        MetricsSecondaryTierManager.MY_TIER_METRIC, 7, ("test_metrics",)
    )
    secondary_tier.stats = secondary_stats
    manager = TieringOffloadingManager(
        primary_tier=primary_tier,
        secondary_tiers=[secondary_tier],
    )

    stats = manager.get_stats()

    assert stats is not None
    assert (
        stats.data["data"][MetricsSecondaryTierManager.MY_TIER_METRIC][
            ("test_metrics",)
        ]
        == 7
    )

    # The primary tier's cache-usage gauge is always reported, so get_stats()
    # never returns None, but the secondary tier has nothing new to report
    # once its stats have been consumed.
    second_stats = manager.get_stats()
    assert second_stats is not None
    assert MetricsSecondaryTierManager.MY_TIER_METRIC not in second_stats.data["data"]


class TestExampleSecondaryTierManager:
    """Tests for ExampleSecondaryTierManager implementation."""

    def test_basic_store_and_lookup(self):
        """Test basic store and lookup operations."""
        mock_view = memoryview(torch.zeros((10, 16), dtype=torch.int8).numpy())
        tier = ExampleSecondaryTierManager(
            offloading_spec=_MOCK_OFFLOADING_SPEC,
            primary_kv_view=mock_view,
            tier_type="example",
            custom_param=67,
        )

        # Initially empty
        chunks = to_keys(range(3))
        assert tier.lookup(chunks[0], _CTX) is LookupResult.MISS

        # Store chunks (simulate with direct insertion for testing)
        tier.chunks[chunks[0]] = True
        tier.chunks[chunks[1]] = True

        # Lookup should find first two chunks
        assert tier.lookup(chunks[0], _CTX) is LookupResult.HIT
        assert tier.lookup(chunks[1], _CTX) is LookupResult.HIT

        # Third chunk not present
        assert tier.lookup(chunks[2], _CTX) is LookupResult.MISS

    def test_config_info_keys_match_the_filled_values(self):
        """A name the declaration misses becomes a dropped label at runtime."""
        mock_view = memoryview(torch.zeros((10, 16), dtype=torch.int8).numpy())
        tier = ExampleSecondaryTierManager(
            offloading_spec=_MOCK_OFFLOADING_SPEC,
            primary_kv_view=mock_view,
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
        region.create_kv_memoryview(),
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
    def manager_setup(self):
        # Create primary tier (CPU-based)
        mock_region = _mock_mmap_region(5)
        self.primary_tier = CPUPrimaryTierOffloadingManager(
            num_chunks=5, mmap_region=mock_region
        )

        mock_view = mock_region.create_kv_memoryview()

        # Create secondary tiers with the primary view
        self.secondary_tier1 = ExampleSecondaryTierManager(
            offloading_spec=_MOCK_OFFLOADING_SPEC,
            primary_kv_view=mock_view,
            tier_type="example",
        )
        self.secondary_tier2 = ExampleSecondaryTierManager(
            offloading_spec=_MOCK_OFFLOADING_SPEC,
            primary_kv_view=mock_view,
            tier_type="example",
        )

        # Create tiered manager
        self.manager = TieringOffloadingManager(
            primary_tier=self.primary_tier,
            secondary_tiers=[self.secondary_tier1, self.secondary_tier2],
        )

    def _simulate_on_schedule_end(self, new_req_ids: list[str] | None = None):
        """Simulate end of scheduler step: lifecycle flush + drain events."""
        ctx = ScheduleEndContext(new_req_ids=new_req_ids or [], preempted_req_ids=())
        self.manager.on_schedule_end(ctx)
        list(self.manager.take_events())

    def _start_request(self, req_context: ReqContext = _CTX):
        if req_context.req_id not in self.manager._req_state:
            self.manager.on_new_request(req_context)

    def test_failed_promotion_finalizes_primary_with_failure(self, manager_setup):
        """A failed promotion still finalizes the primary slots with
        success=False; the tier corrects its own verdict."""
        from unittest.mock import patch

        from vllm.v1.kv_offload.tiering.base import JobResult

        self._start_request()
        # Register an in-flight promotion job for tier1 by hand.
        job_id = self.manager._next_job_id()
        self.manager._register_job(
            TransferJob(
                job_id=job_id,
                keys=to_keys([1, 2]),
                chunk_ids=np.array([0, 1], dtype=np.int64),
                is_promotion=True,
                req_context=_CTX,
            ),
            0,
        )
        failed = JobResult(job_id=job_id, success=False)
        with (
            patch.object(
                self.secondary_tier1, "get_finished_jobs", return_value=[failed]
            ),
            patch.object(self.primary_tier, "complete_write") as completed,
        ):
            self.manager._process_finished_jobs()
        completed.assert_called_once_with(to_keys([1, 2]), _CTX, False)

    def test_successful_promotion_finalizes_primary_with_success(self, manager_setup):
        from unittest.mock import patch

        from vllm.v1.kv_offload.tiering.base import JobResult

        self._start_request()
        job_id = self.manager._next_job_id()
        self.manager._register_job(
            TransferJob(
                job_id=job_id,
                keys=to_keys([1]),
                chunk_ids=np.array([0], dtype=np.int64),
                is_promotion=True,
                req_context=_CTX,
            ),
            0,
        )
        ok = JobResult(job_id=job_id, success=True)
        with (
            patch.object(self.secondary_tier1, "get_finished_jobs", return_value=[ok]),
            patch.object(self.primary_tier, "complete_write") as completed,
        ):
            self.manager._process_finished_jobs()
        completed.assert_called_once_with(to_keys([1]), _CTX, True)

    def test_on_step_end_reports_tier_events_and_stats(
        self, manager_setup, monkeypatch
    ):
        event = OffloadingEvent(to_keys([1]), Medium.CPU, removed=False)
        stats = OffloadingConnectorStats()
        stats.increase_counter(_ConnectorMetricName.ALLOCATION_FAILURE)
        monkeypatch.setattr(self.primary_tier, "take_events", lambda: [event])
        monkeypatch.setattr(self.primary_tier, "get_stats", lambda: stats)

        result = self.manager.on_step_end(StepEndContext())

        assert result.events == [event]
        assert result.stats is not None
        assert result.stats.reduce()[_ConnectorMetricName.ALLOCATION_FAILURE] == 1

    def test_on_step_end_completes_loads_and_failed_stores(self, manager_setup):
        loaded, failed = to_keys([0]), to_keys([1])
        self.primary_tier.prepare_store(loaded, _CTX, trigger=StoreTrigger.ON_COMPUTE)
        self.primary_tier.complete_store(loaded, _CTX, trigger=StoreTrigger.ON_COMPUTE)
        self._start_request()
        self.manager.prepare_load(loaded, _CTX)
        self.manager.prepare_store(failed, _CTX, trigger=StoreTrigger.ON_COMPUTE)

        self.manager.on_step_end(
            StepEndContext(
                [
                    CompletedTransfer(loaded, _CTX, trigger=None),
                    CompletedTransfer(
                        failed, _CTX, trigger=StoreTrigger.ON_COMPUTE, success=False
                    ),
                ]
            )
        )

        stats = self.primary_tier.get_stats()
        assert stats is not None
        assert stats.reduce()[CPUOffloadingMetrics.CPU_CACHE_USAGE_PERC] == 0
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
            chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None
        assert len(result.keys_to_store) == 3

        # Complete store
        self.manager.complete_store(
            chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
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
            chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None

        # Complete store (triggers cascade via submit_store on each tier)
        self.manager.complete_store(
            chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )

        # submit_store was called once per secondary tier
        tier1_submit_store.assert_called_once()
        tier2_submit_store.assert_called_once()

        # Chunks should be in both secondary tiers
        assert self.secondary_tier1.get_num_chunks() == 3
        assert self.secondary_tier2.get_num_chunks() == 3

        # Verify chunks are present
        assert all(
            self.secondary_tier1.lookup(c, _CTX) is LookupResult.HIT for c in chunks
        )
        assert all(
            self.secondary_tier2.lookup(c, _CTX) is LookupResult.HIT for c in chunks
        )

    def test_read_only_tier_is_never_stored_to(self, manager_setup, monkeypatch):
        """A tier that cannot write gets no store job, so no primary chunk is
        pinned for a transfer that would never complete."""
        self.secondary_tier1.access_mode = OffloadAccessMode.READ
        tier1_submit_store = MagicMock(wraps=self.secondary_tier1.submit_store)
        monkeypatch.setattr(self.secondary_tier1, "submit_store", tier1_submit_store)
        chunks = to_keys(range(3))

        self._start_request()
        result = self.manager.prepare_store(
            chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None
        self.manager.complete_store(
            chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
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
        result = self.manager.lookup(chunk, _CTX)

        tier1_lookup.assert_not_called()
        assert result is LookupResult.MISS

    def test_ref_cnt_protection_during_cascade(self, manager_setup):
        """Test that ref_cnt protects chunks during cascade."""
        chunks = to_keys(range(3))

        # Store to primary
        self._start_request()
        result = self.manager.prepare_store(
            chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None
        self.manager.complete_store(
            chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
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

    def test_lookup_from_primary(self, manager_setup):
        """Test lookup when chunks are in primary tier."""
        chunks = to_keys(range(3))

        # Store chunks
        self._start_request()
        self.manager.prepare_store(chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.complete_store(
            chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )

        # Lookup should find all chunks in primary
        assert count_hits(self.manager, chunks) == 3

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

        # Lookup each chunk to initiate promotion for all of them
        for chunk in chunks:
            result = self.manager.lookup(chunk, _CTX)
            assert result is LookupResult.HIT_PENDING  # promotion initiated

        # End of step 1: flushes deferred submit_load() calls
        self._simulate_on_schedule_end()

        # End of step 2: processes the completed promotion jobs
        self._simulate_on_schedule_end()

        stats = self.manager.get_stats()
        assert stats is not None
        reduced = stats.reduce()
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
        assert self.manager.commit_hits(chunks, _CTX) == dict.fromkeys(chunks, source)

        # A later request sees the chunks as ordinary host-memory primary hits.
        later_context = ReqContext(req_id="later")
        self.manager.on_new_request(later_context)
        assert all(
            self.manager.lookup(chunk, later_context) is LookupResult.HIT
            for chunk in chunks
        )
        assert self.manager.commit_hits(chunks, later_context) == dict.fromkeys(
            chunks, CacheHitSource.HOST
        )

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

        for chunk in chunks:
            assert self.manager.lookup(chunk, _CTX) is LookupResult.HIT_PENDING

        self._simulate_on_schedule_end()
        self._simulate_on_schedule_end()

        assert [
            self.primary_tier.lookup(chunk, _CTX) for chunk in chunks
        ] == expected_results
        expected_source_keys = (
            set()
            if successful_indices is None
            else {chunks[i] for i in successful_indices}
        )
        assert set(self.manager._req_state[_CTX.req_id].plan_sources) == (
            expected_source_keys
        )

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
        for chunk in chunks:
            assert self.manager.lookup(chunk, _CTX) is LookupResult.HIT_PENDING
        self._simulate_on_schedule_end()
        self._simulate_on_schedule_end()
        return events

    def _reduced_stats(self) -> dict[str, int | float]:
        stats = self.manager.get_stats()
        assert stats is not None
        return stats.reduce()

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
        assert [self.primary_tier.lookup(c, _CTX) for c in chunks] == [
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

        output = self.primary_tier.prepare_write(chunk, _CTX)
        assert output is not None
        assert isinstance(output.store_spec, CPULoadStoreSpec)
        assert list(output.store_spec.chunk_ids) != [held]
        self.primary_tier.complete_write(chunk, _CTX, True)

        self._release(events)
        assert self.primary_tier.lookup(chunk[0], _CTX) is LookupResult.HIT

    def test_deferred_release_partial_failure_holds_only_failed_chunks(
        self, manager_setup, monkeypatch
    ):
        self._start_request()
        chunks = to_keys(range(3))
        events = self._promote_with_deferred_release(
            monkeypatch, chunks, successful_indices=(0,)
        )

        assert self.primary_tier.lookup(chunks[0], _CTX) is LookupResult.HIT
        assert self.primary_tier.num_deferred_release_chunks == 2
        self._release(events)
        assert self.primary_tier.num_deferred_release_chunks == 0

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
        assert self.primary_tier.prepare_write(chunk, _CTX) is not None
        self.primary_tier.complete_write(chunk, _CTX, True)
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
            assert self.manager.lookup(chunk, _CTX) is LookupResult.MISS

        stats = self.manager.get_stats()
        assert stats is not None
        reduced = stats.reduce()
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

        # First lookup finds the chunk in a secondary tier and defers.
        assert self.manager.lookup(chunk, _CTX) is LookupResult.HIT_PENDING

        # Promotion is not treated as unresolved secondary lookup time.
        self._simulate_on_schedule_end(new_req_ids=[_CTX.req_id])
        stats = self.manager.get_stats()
        assert stats is not None
        reduced = stats.reduce()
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
        assert self.manager.lookup(chunk, _CTX) is LookupResult.HIT

        stats = self.manager.get_stats()
        if stats is not None:
            assert not has_histogram_count(
                stats.reduce(), TieringOffloadingMetrics.LOOKUP_ASYNC_DELAY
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
            MagicMock(side_effect=[LookupResult.RETRY, LookupResult.HIT]),
        )

        # First lookup is deferred by the secondary tier.
        assert self.manager.lookup(chunk, ctx) is LookupResult.RETRY

        stats = self.manager.get_stats()
        if stats is not None:
            assert not has_histogram_count(
                stats.reduce(), TieringOffloadingMetrics.LOOKUP_ASYNC_DELAY
            )

        assert self.manager.lookup(chunk, ctx) is LookupResult.HIT_PENDING

        stats = self.manager.get_stats()
        assert stats is not None
        reduced = stats.reduce()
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
        self.manager.prepare_store(chunks[:3], _CTX, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.complete_store(
            chunks[:3], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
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
            chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None
        assert len(result.keys_to_store) == 5
        self.manager.complete_store(
            chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )

        # End of step: release ref_cnt from cascade
        self._simulate_on_schedule_end()

        # Now try to store 2 more chunks (should trigger eviction)
        more_chunks = to_keys(range(5, 7))
        result = self.manager.prepare_store(
            more_chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE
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
        self.manager.prepare_store(to_keys(range(3)), _CTX, trigger=trigger)
        self.manager.complete_store(to_keys(range(3)), _CTX, trigger=trigger)
        self._simulate_on_schedule_end()
        ctx = self._make_request_level_request(monkeypatch, "req_partial")
        offer = to_keys([0, 3, 4, 5, 1, 2])
        for position, key in enumerate(offer, start=1):
            ctx.set_offload_key_position(key, position * 16)

        # 2 free chunks, and the offered resident chunks are not evicted.
        result = self.manager.prepare_store(offer, ctx, trigger=trigger)

        assert result is not None
        assert result.keys_to_store == to_keys([3, 4])
        assert result.keys_to_retry == to_keys([5, 1, 2])
        assert self._cascaded_keys_for("req_partial") == [set(to_keys([0]))]

        self.manager.complete_store(result.keys_to_store, ctx, trigger=trigger)
        result = self.manager.prepare_store(to_keys([5, 1, 2]), ctx, trigger=trigger)

        assert result is not None
        assert result.keys_to_store == to_keys([5])
        assert not result.keys_to_retry
        cascaded = [k for keys in self._cascaded_keys_for("req_partial") for k in keys]
        assert sorted(cascaded) == sorted(to_keys([0, 1, 2, 3, 4]))

    def test_request_order_survives_late_cascade_completion(self, manager_setup):
        """Cascade completion must not replace request order with I/O order."""
        chunks = to_keys(range(5))
        self._start_request()
        output = self.manager.prepare_store(
            chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert output is not None
        self.manager.complete_store(
            chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )

        # Finalize while both secondary-tier cascades still pin primary chunks.
        self.manager.on_request_finished(_CTX)
        self._simulate_on_schedule_end()
        self._simulate_on_schedule_end()

        evict_ctx = ReqContext(req_id="evict")
        self._start_request(evict_ctx)
        output = self.manager.prepare_store(
            to_keys([5]), evict_ctx, trigger=StoreTrigger.ON_COMPUTE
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
                old_blocks, old_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        self.manager.on_request_finished(old_ctx)

        new_blocks = to_keys(range(2, 5))
        new_ctx = ReqContext(req_id="new")
        self._start_request(new_ctx)
        assert (
            self.manager.prepare_store(
                new_blocks, new_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        self.manager.complete_store(
            new_blocks, new_ctx, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        self.manager.on_request_finished(new_ctx)

        # The old GPU->primary write lands after the newer request finished.
        # Its cascade pins must not turn it into the more recent request.
        self.manager.complete_store(
            old_blocks, old_ctx, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        self._simulate_on_schedule_end()
        self._simulate_on_schedule_end()

        evict_ctx = ReqContext(req_id="evict")
        self._start_request(evict_ctx)
        output = self.manager.prepare_store(
            to_keys([5]), evict_ctx, trigger=StoreTrigger.ON_COMPUTE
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
            chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None

        # Complete store with failure — cascade must not happen
        self.manager.complete_store(
            chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE, success=False
        )

        # submit_store was never called on either secondary tier
        tier1_submit_store.assert_not_called()
        tier2_submit_store.assert_not_called()

    def test_held_promotions_keep_primary_hits(self, manager_setup):
        chunks = to_keys(range(2))
        self._start_request()
        self.manager.prepare_store(chunks[:1], _CTX, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.complete_store(
            chunks[:1], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        self.secondary_tier1.chunks[chunks[1]] = True

        self.manager._promotions_held = True

        assert self.manager.lookup(chunks[0], _CTX) is LookupResult.HIT
        assert self.manager.lookup(chunks[1], _CTX) is LookupResult.MISS

    def test_reset_holds_promotions_until_flushed(self, manager_setup):
        chunk = to_keys(range(1))[0]
        self._start_request()
        self.secondary_tier1.chunks[chunk] = True

        self.manager.reset_cache()
        assert self.manager.lookup(chunk, _CTX) is LookupResult.MISS

        self.manager.on_reset_flushed()
        assert self.manager.lookup(chunk, _CTX) is not LookupResult.MISS

    def test_lookup_batches_submit_load_per_request(self, manager_setup, monkeypatch):
        """lookup() defers submit_load until on_schedule_end(), one per request.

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

        # All lookups return HIT_PENDING: secondary hit triggers promotion
        assert self.manager.lookup(chunks[0], ctx_a) is LookupResult.HIT_PENDING
        assert self.manager.lookup(chunks[1], ctx_a) is LookupResult.HIT_PENDING
        assert self.manager.lookup(chunks[2], ctx_b) is LookupResult.HIT_PENDING
        assert self.manager.lookup(chunks[3], ctx_b) is LookupResult.HIT_PENDING

        # submit_load must not fire during lookup - only at end of step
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

    def test_lookup_shared_chunk_no_duplicate_promotion(
        self, manager_setup, monkeypatch
    ):
        """A chunk looked up by two requests in the same step is promoted once.

        The first lookup initiates promotion (returns None via secondary hit).
        The second lookup sees ref_cnt=-1 on the primary slot and returns None
        via the primary in-flight path — without triggering a second promotion.
        """
        shared_chunk = to_keys([0])[0]
        self.secondary_tier1.chunks[shared_chunk] = True

        tier1_submit_load = MagicMock(wraps=self.secondary_tier1.submit_load)
        monkeypatch.setattr(self.secondary_tier1, "submit_load", tier1_submit_load)

        ctx_a = ReqContext(req_id="req_a")
        ctx_b = ReqContext(req_id="req_b")

        result_a = self.manager.lookup(shared_chunk, ctx_a)
        result_b = self.manager.lookup(shared_chunk, ctx_b)

        # Both lookups find the shared_chunk and trigger promotion
        # returning HIT_PENDING.
        assert result_a is LookupResult.HIT_PENDING
        assert result_b is LookupResult.HIT_PENDING

        self._simulate_on_schedule_end()

        # Only one submit_load call despite two lookups
        tier1_submit_load.assert_called_once()
        job_metadata = tier1_submit_load.call_args.args[0]
        assert list(job_metadata.keys) == [shared_chunk]
        assert job_metadata.req_context is ctx_a

    def test_complete_store_forwards_req_context_to_submit_store(
        self, manager_setup, monkeypatch
    ):
        """complete_store cascades to secondary tiers with the correct req_context."""
        chunks = to_keys(range(2))

        tier1_submit_store = MagicMock(wraps=self.secondary_tier1.submit_store)
        monkeypatch.setattr(self.secondary_tier1, "submit_store", tier1_submit_store)

        ctx = ReqContext(req_id="req_ctx", kv_transfer_params={"key": "value"})

        self._start_request(ctx)
        self.manager.prepare_store(chunks, ctx, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.complete_store(
            chunks, ctx, trigger=StoreTrigger.ON_COMPUTE, success=True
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
        self.manager.prepare_store(chunks, ctx, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.on_request_finished(ctx)

        assert calls == [("primary_finish", ctx.req_id)]
        tier1_on_request_finished.assert_not_called()
        tier2_on_request_finished.assert_not_called()

        self.manager.complete_store(
            chunks, ctx, trigger=StoreTrigger.ON_COMPUTE, success=True
        )

        assert calls == [
            ("primary_finish", ctx.req_id),
            ("submit_store_1", ctx.req_id),
            ("submit_store_2", ctx.req_id),
            ("secondary_finish_1", ctx.req_id),
            ("secondary_finish_2", ctx.req_id),
        ]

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
        self.manager.prepare_store(chunks, ctx, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.on_request_finished(ctx)

        tier1_on_request_finished.assert_not_called()
        tier2_on_request_finished.assert_not_called()

        self.manager.complete_store(
            chunks, ctx, trigger=StoreTrigger.ON_COMPUTE, success=False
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
        self.manager.prepare_store(chunks, ctx, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.on_request_finished(ctx)

        tier1_on_request_finished.assert_not_called()
        tier2_on_request_finished.assert_not_called()

        self.manager.reset_cache()

        tier1_on_request_finished.assert_called_once_with(ctx)
        tier2_on_request_finished.assert_called_once_with(ctx)
        assert self.manager._req_state == {}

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
        self.manager.prepare_store(initial_chunks, ctx, trigger=StoreTrigger.ON_COMPUTE)
        assert self.manager._req_state[ctx.req_id].pending_primary_stores == 1

        self.manager.reset_cache()

        assert ctx.req_id in self.manager._req_state
        assert self.manager._req_state[ctx.req_id].pending_primary_stores == 0
        tier1_on_request_finished.assert_not_called()
        tier2_on_request_finished.assert_not_called()

        self.manager.prepare_store(resumed_chunks, ctx, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.complete_store(
            resumed_chunks, ctx, trigger=StoreTrigger.ON_COMPUTE, success=True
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
            existing_chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None
        self.manager.complete_store(
            existing_chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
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
            all_chunks, ctx, trigger=StoreTrigger.ON_COMPUTE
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
        self, monkeypatch: pytest.MonkeyPatch, req_id: str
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
            self.manager.prepare_store(keys, _CTX, trigger=StoreTrigger.ON_COMPUTE)
            is not None
        )
        self.manager.complete_store(
            keys, _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        self._simulate_on_schedule_end()

        ctx = self._make_request_level_request(monkeypatch, "req_cascade")
        monkeypatch.setattr(
            self.manager.primary_tier,
            "lookup",
            lambda key, req_context: LookupResult.RETRY,
        )

        with pytest.raises(AssertionError):
            self.manager._cascade_existing_chunks_to_request_level_tiers(keys, ctx, {0})

    def _start_in_flight_primary_write(self, keys: list[OffloadKey]) -> ReqContext:
        """Leave a GPU->primary write for `keys` open, so they look present to
        prepare_store but are not yet readable."""
        writer_ctx = ReqContext(req_id="req_writer")
        self._start_request(writer_ctx)
        assert (
            self.manager.prepare_store(
                keys, writer_ctx, trigger=StoreTrigger.ON_COMPUTE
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
        result = self.manager.prepare_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
        assert result is not None
        assert not result.keys_to_store
        assert not self._cascaded_keys_for(ctx.req_id)

        self.manager.complete_store(
            keys, writer_ctx, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        self._simulate_on_schedule_end()

        assert self._cascaded_keys_for(ctx.req_id) == [set(keys)]

    def test_deferred_cascade_holds_request_from_finalization(
        self, manager_setup, monkeypatch
    ):
        """A request that finishes with keys still deferred must stay alive, or
        its tiers are torn down before the peer is ever served."""
        keys = to_keys(range(3))
        writer_ctx = self._start_in_flight_primary_write(keys)

        ctx = self._make_request_level_request(monkeypatch, "req_cascade")
        result = self.manager.prepare_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
        assert result is not None
        assert not result.keys_to_store
        self.manager.on_request_finished(ctx)

        assert ctx.req_id in self.manager._req_state
        assert self.manager.has_pending_work()

        self.manager.complete_store(
            keys, writer_ctx, trigger=StoreTrigger.ON_COMPUTE, success=True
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
        result = self.manager.prepare_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
        assert result is not None
        assert not result.keys_to_store
        self.manager.on_request_finished(ctx)

        self.manager.complete_store(
            keys, writer_ctx, trigger=StoreTrigger.ON_COMPUTE, success=False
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
        self.manager.prepare_store(chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.complete_store(
            chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        assert self.manager._jobs

        # Pending promotion submission (deferred — no on_schedule_end after
        # the lookup that staged it).
        promo_chunk = to_keys([99])[0]
        self.secondary_tier1.chunks[promo_chunk] = True
        assert (
            self.manager.lookup(promo_chunk, ReqContext(req_id="pending"))
            is LookupResult.HIT_PENDING
        )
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
        assert set(self.manager._req_state) == {_CTX.req_id, rl_ctx.req_id}
        assert self.manager._processed_jobs_this_step is False

        # Primary tier reset to a fresh state.
        assert self.primary_tier._num_allocated_chunks == 0
        assert self.primary_tier._free_list == []
        for chunk in chunks:
            assert self.primary_tier.lookup(chunk, _CTX) is LookupResult.MISS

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
        self.manager.prepare_store(chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.complete_store(
            chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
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
        self.manager.prepare_store(chunks[:1], _CTX, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.complete_store(
            chunks[:1], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        self.secondary_tier1.chunks[chunks[1]] = True

        # Secondaries have medium=CPU, so load_tier_filter skips them.
        tier1_lookup = MagicMock(wraps=self.secondary_tier1.lookup)
        monkeypatch.setattr(self.secondary_tier1, "lookup", tier1_lookup)

        ctx = ReqContext(req_id="r1", load_tier_filter=load_tier_filter)
        assert self.manager.lookup(chunks[0], ctx) is LookupResult.HIT
        assert self.manager.lookup(chunks[1], ctx) is LookupResult.MISS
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
        assert self.manager.lookup(chunks[0], ctx) is LookupResult.HIT_PENDING
        tier1_lookup.assert_called()

    def test_commit_hits_reports_the_recorded_provenance(self, manager_setup):
        resident, secondary = to_keys([30, 31])
        self._start_request()
        self.manager.prepare_store([resident], _CTX, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.complete_store(
            [resident], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        self._simulate_on_schedule_end()
        self.secondary_tier1.chunks[secondary] = True
        # The walk promotes the secondary copy and records its origin.
        assert self.manager.lookup(secondary, _CTX) is LookupResult.HIT_PENDING

        sources = self.manager.commit_hits([resident, secondary], _CTX)

        assert sources == {
            resident: CacheHitSource.HOST,
            secondary: self.secondary_tier1.cache_hit_source,
        }

    def test_commit_hits_refuses_the_set_when_a_key_is_missing(self, manager_setup):
        resident, missing = to_keys([32, 33])
        self._start_request()
        self.manager.prepare_store([resident], _CTX, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.complete_store(
            [resident], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        self._simulate_on_schedule_end()

        assert self.manager.commit_hits([resident, missing], _CTX) is None
        assert self.manager._req_state[_CTX.req_id].plan_sources == {}

    def test_commit_hits_empty_set_releases_the_plan(self, manager_setup):
        chunk = to_keys([34])[0]
        self._start_request()
        self.manager.prepare_store([chunk], _CTX, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.complete_store(
            [chunk], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        self._simulate_on_schedule_end()
        assert self.manager.commit_hits([chunk], _CTX) is not None

        assert self.manager.commit_hits((), _CTX) is None
        assert self.manager._req_state[_CTX.req_id].plan_sources == {}

    def test_commit_hits_repeat_reconciles_the_plan(self, manager_setup):
        kept, dropped = to_keys([35, 36])
        self._start_request()
        for key in (kept, dropped):
            self.manager.prepare_store([key], _CTX, trigger=StoreTrigger.ON_COMPUTE)
            self.manager.complete_store(
                [key], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
            )
        self._simulate_on_schedule_end()

        assert self.manager.commit_hits([kept, dropped], _CTX) is not None
        assert self.manager.commit_hits([kept], _CTX) == {kept: CacheHitSource.HOST}
        assert set(self.manager._req_state[_CTX.req_id].plan_sources) == {kept}

    def test_repeat_commit_refuses_an_evicted_recorded_key(self, manager_setup):
        """A key the plan recorded but that was evicted while the request
        waited refuses the commit, so the request recomputes."""
        chunk = to_keys([47])[0]
        self._start_request()
        self.manager.prepare_store([chunk], _CTX, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.complete_store(
            [chunk], _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        self._simulate_on_schedule_end()
        assert self.manager.commit_hits([chunk], _CTX) is not None
        self._simulate_on_schedule_end()

        # Evict the key by filling the primary tier.
        for key in to_keys(range(60, 65)):
            assert self.primary_tier.prepare_write([key], _CTX) is not None
            self.primary_tier.complete_write([key], _CTX, success=True)
        assert self.primary_tier.lookup(chunk, _CTX) is LookupResult.MISS

        assert self.manager.commit_hits([chunk], _CTX) is None


class TestTieringOffloadingWithoutSecondaryTiers:
    """Test TieringOffloadingManager with no secondary tiers (backward compat)."""

    def test_works_without_secondary_tiers(self):
        """Test that manager works with empty secondary_tiers list."""
        primary_tier = CPUPrimaryTierOffloadingManager(
            num_chunks=5, mmap_region=_mock_mmap_region(5)
        )

        # Create manager with no secondary tiers
        manager = TieringOffloadingManager(
            primary_tier=primary_tier, secondary_tiers=[]
        )

        chunks = to_keys(range(3))

        # Should work like a regular OffloadingManager
        manager.on_new_request(_CTX)
        result = manager.prepare_store(chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE)
        assert result is not None
        manager.complete_store(
            chunks, _CTX, trigger=StoreTrigger.ON_COMPUTE, success=True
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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_tiering_manager_reports_one_config_info_series_for_each_tier():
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
    secondary_tiers = [
        MetricsSecondaryTierManager(
            offloading_spec=_MOCK_OFFLOADING_SPEC,
            primary_kv_view=mock_region.create_kv_memoryview(),
            tier_type="test_metrics",
        )
        for _ in range(2)
    ]
    manager = TieringOffloadingManager(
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
        primary_tier=CPUPrimaryTierOffloadingManager(
            num_chunks=5, mmap_region=mock_region
        ),
        secondary_tiers=[],
    )

    assert manager.config_info() == [{"tier": "0:primary"}]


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
        primary_tier=_TwoMappingPrimary(num_chunks=5, mmap_region=mock_region),
        secondary_tiers=[],
    )

    with pytest.raises(ValueError):
        manager.config_info()


def test_tiering_manager_keeps_the_tier_label_out_of_the_tier_mapping():
    """The manager adds the tier label to a copy. A tier that returns a stored
    mapping must not gain a foreign key that outlives the call."""

    class _StoredInfoTier(MetricsSecondaryTierManager):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.info: dict[str, str] = {"path": "/mnt/a"}

        def config_info(self):
            return self.info

    mock_region = _mock_mmap_region(5)
    tier = _StoredInfoTier(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        primary_kv_view=mock_region.create_kv_memoryview(),
        tier_type="test_metrics",
    )
    manager = TieringOffloadingManager(
        primary_tier=CPUPrimaryTierOffloadingManager(
            num_chunks=5, mmap_region=mock_region
        ),
        secondary_tiers=[tier],
    )

    manager.config_info()

    assert tier.info == {"path": "/mnt/a"}


def test_tiering_spec_declares_the_config_info_keys_the_manager_fills():
    """The spec declares the info label names in the API-server process, and
    the manager fills the values in the engine process. A drift between the two
    empties every declared label and drops every filled value, so this pins
    both sides to the same literal names. The frontend reads a value by name,
    so the order of the names does not have to agree."""
    tier_configs = [{"type": "test_metrics"}, {"type": "test_metrics"}]
    mock_region = _mock_mmap_region(5)
    manager = TieringOffloadingManager(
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
                primary_kv_view=mock_region.create_kv_memoryview(),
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


def test_tiering_spec_segments_region_and_skips_scheduler_prefault(monkeypatch):
    """The scheduler maps the workers' segments without pre-faulting or pinning
    them, and releasing its mapping leaves the workers' files in place."""
    page = region_module.mmap.PAGESIZE
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", page)
    populated: list[int] = []
    monkeypatch.setattr(
        region_module,
        "_get_populate_write_fn",
        lambda _: lambda mmap_obj, offset, length: populated.append(offset),
    )
    monkeypatch.setattr(
        tiering_spec_module, "CPUOffloadingWorker", lambda **kw: kw["mmap_region"]
    )
    config = make_offloading_config(
        spec_name="TieringOffloadingSpec",
        engine_id=f"test-tiering-{uuid.uuid4()}",
        cpu_bytes_to_use=8 * 2 * page,
        worker_kv_bytes_per_block=page,
        world_size=2,
    )
    worker = cast(
        region_module.SharedOffloadRegion,
        TieringOffloadingSpec(config).create_worker(MagicMock()),
    )
    spec = TieringOffloadingSpec(config)
    try:
        worker_populated = len(populated)
        manager = spec.get_manager()
        scheduler = spec._scheduler_mmap
        assert scheduler is not None
        assert worker_populated > 0 and len(populated) == worker_populated
        assert len(scheduler._segments) > 1
        assert scheduler._segments == worker._segments
        assert not scheduler.is_pinned
        manager.shutdown()
        assert all(os.path.exists(path) for path, _, _ in worker._segments)
    finally:
        worker.cleanup()


def test_cascade_store_feeds_backpressure_only_written_bytes(tmp_path, monkeypatch):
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
        primary_kv_view=primary.get_kv_memoryview(),
        tier_type="fs",
        root_dir=str(tmp_path),
        backpressure_detector=detector,
    )
    manager = TieringOffloadingManager(primary_tier=primary, secondary_tiers=[tier])
    block_size = tier._block_size

    update_bytes: list[int] = []
    real_update = detector.update

    def recording_update(submit_time: float, num_bytes: int) -> None:
        update_bytes.append(num_bytes)
        real_update(submit_time, num_bytes)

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
            assert manager.prepare_store(keys, _CTX, trigger=trigger) is not None
            manager.complete_store(keys, _CTX, trigger=trigger)  # cascades to fs tier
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


def test_tiering_forwards_hints_and_schedule_end_to_primary(monkeypatch):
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
        primary_kv_view=primary.get_kv_memoryview(),
        tier_type="example",
    )
    manager = TieringOffloadingManager(
        primary_tier=primary, secondary_tiers=[secondary]
    )
    k1, k2, k3, k4 = to_keys([1, 2, 3, 4])
    trigger = StoreTrigger.ON_COMPUTE
    step = ScheduleEndContext(new_req_ids=(), preempted_req_ids=())

    def env(msg: str, kind: str, lid: str, ttl_s: float | None = None):
        payload: dict[str, object] = {"lease_id": lid}
        if ttl_s is not None:
            payload["ttl_s"] = ttl_s
        return KvHintsEnvelope("0.1", msg, [KvHintAction("a1", kind, "1.0", payload)])

    def store(keys, ctx):
        for i, key in enumerate(keys):
            ctx.set_offload_key_position(key, 16 * (i + 1))
        manager.on_new_request(ctx)
        out = manager.prepare_store(keys, ctx, trigger=trigger)
        assert out is not None
        if out.keys_to_store:
            manager.complete_store(out.keys_to_store, ctx, trigger=trigger)
            secondary.drain_jobs()
        manager.on_request_finished(ctx)
        manager.on_schedule_end(step)
        return out.evicted_keys

    store([k1], ReqContext("r1", kv_hints=env("m1", "cpu.retain", "L1", 30.0)))
    store([k2], ReqContext("r2"))
    assert store([k3], ReqContext("r3")) == [k2]

    # on_new_request forwards the release immediately.
    rel_env = env("m2", "cpu.release", "L1")
    assert store([k4], ReqContext("r4", kv_hints=rel_env)) == [k1]

    # on_schedule_end forwards TTL expiry to primary.
    r5 = ReqContext("r5", kv_hints=env("m3", "cpu.retain", "L2", 10.0))
    manager.on_new_request(r5)
    assert manager.lookup(k3, r5) is LookupResult.HIT
    manager.prepare_load([k3], r5)
    manager.complete_load([k3], r5)
    manager.on_request_finished(r5)
    assert retention_events[-1] == (k3, True)
    now[0] += 10.0
    manager.on_schedule_end(step)
    assert retention_events[-1] == (k3, False)
    secondary.shutdown()


def test_tiering_promotion_restores_lease(monkeypatch):
    from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
    from vllm.v1.kv_offload.cpu import retention as retention_module

    monkeypatch.setattr(retention_module.time, "monotonic", lambda: 100.0)
    trigger = StoreTrigger.ON_COMPUTE
    step = ScheduleEndContext(new_req_ids=(), preempted_req_ids=())

    def make_pair(num_chunks: int):
        primary = CPUPrimaryTierOffloadingManager(
            num_chunks=num_chunks, mmap_region=_mock_mmap_region(num_chunks)
        )
        sec = MetricsSecondaryTierManager(
            offloading_spec=_MOCK_OFFLOADING_SPEC,
            primary_kv_view=primary.get_kv_memoryview(),
            tier_type="test_metrics",
        )
        return TieringOffloadingManager(
            primary_tier=primary, secondary_tiers=[sec]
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
        ctx.set_offload_key_position(k, 16)
        mgr.on_new_request(ctx)
        out = mgr.prepare_store([k], ctx, trigger=trigger)
        assert out is not None
        mgr.complete_store(out.keys_to_store, ctx, trigger=trigger)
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
    assert mgr.lookup(k1, promo) is LookupResult.HIT_PENDING
    mgr.on_schedule_end(step)
    sec.finished_jobs.append(
        JobResult(job_id=sec.submitted_loads.pop().job_id, success=True)
    )
    mgr.on_schedule_end(step)
    mgr.on_request_finished(promo)

    evict_ctx = ReqContext("evict")
    mgr.on_new_request(evict_ctx)
    out = mgr.prepare_store(to_keys([4]), evict_ctx, trigger=trigger)
    assert out is not None and out.evicted_keys == [k3]
    mgr.complete_store(out.keys_to_store, evict_ctx, trigger=trigger)
    mgr.on_schedule_end(step)
    sec.finished_jobs.extend(
        JobResult(job_id=j.job_id, success=True) for j in sec.submitted_stores
    )
    sec.submitted_stores.clear()
    mgr.on_schedule_end(step)

    # k1 is now older than k4, but the promotion restored its lease.
    out = mgr.prepare_store(to_keys([5]), evict_ctx, trigger=trigger)
    assert out is not None and out.evicted_keys == to_keys([4])

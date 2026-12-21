# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared fixtures and helpers for the tiering tests."""

import mmap
import threading
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.test_config import (
    _make_vllm_config,
)
from tests.v1.kv_connector.unit.offloading_connector.utils import make_kv_cache_group
from tests.v1.kv_connector.unit.utils import as_single_stage
from tests.v1.kv_offload.conftest import positions_for
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.tiering.base import SecondaryTierManager
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
    TieringTransferJob,
)
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec


@pytest.fixture
def manager_lock() -> threading.Lock:
    """Fresh lock shared by a test's TieringOffloadingManager and its tiers.

    Rule: a test that composes a TieringOffloadingManager builds its tiers
    and the manager on this lock (ParentContext.lock is the manager's lock).
    A test that exercises a tier standalone, with no manager, is free to
    give the tier its own throwaway lock.
    """
    return threading.Lock()


def make_gqa_offloading_spec(
    tp_size: int,
    *,
    canonical: bool = True,
    layout: str = "LBNHC",
    total_kv_heads: int = 1,
    block_size: int = 64,
    head_size: int = 128,
) -> TieringOffloadingSpec:
    """Build a TieringOffloadingSpec for a GQA attention layer via
    build_offloading_config."""
    config = _make_vllm_config(
        tensor_parallel_size=tp_size,
        extra_config={"canonical_layout": canonical, "cpu_bytes_to_use": 1 << 20},
    )
    get_kv_heads = config.model_config.get_total_num_kv_heads
    assert isinstance(get_kv_heads, MagicMock)
    get_kv_heads.return_value = total_kv_heads
    config.cache_config.kv_cache_layout = layout
    config.parallel_config.distributed_executor_backend = "mp"
    cache_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=max(1, total_kv_heads // tp_size),
        head_size=head_size,
        dtype=torch.float16,
    )
    kv_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group(["layer"], cache_spec)],
    )
    return TieringOffloadingSpec(
        build_offloading_config(config, as_single_stage(kv_config))
    )


def _wait_tiering_idle(
    manager: TieringOffloadingManager,
    timeout: float = 5.0,
) -> None:
    sched_ctx = ScheduleEndContext(
        new_req_ids=[], preempted_req_ids=(), live_plan_req_ids=()
    )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with manager.lock:
            manager.on_schedule_end(sched_ctx)
            if not manager._transfer_jobs:
                return
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for tiered transfer jobs to settle")


def _lookup_and_promote(
    manager: TieringOffloadingManager,
    keys: list[OffloadKey],
    req_ctx: ReqContext,
    timeout: float = 5.0,
) -> None:
    sched_ctx = ScheduleEndContext(
        new_req_ids=[], preempted_req_ids=(), live_plan_req_ids=()
    )
    positions = positions_for(keys)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with manager.lock:
            results = [manager.lookup(k, req_ctx) for k in keys]
            if all(r == LookupResult.HIT for r in results):
                return
            assert all(
                r in (LookupResult.HIT, LookupResult.HIT_PENDING, LookupResult.RETRY)
                for r in results
            ), f"Unexpected lookup results during promotion: {results}"
            # Lookup only discovers; commit_hits() starts the promotion.
            if LookupResult.RETRY not in results:
                assert manager.commit_hits(keys, positions, req_ctx) is not None
            manager.on_schedule_end(sched_ctx)
        time.sleep(0.01)
    raise AssertionError(f"Timed out promoting keys {keys}")


def run_eviction_and_cross_tp_restart_promotion(
    *,
    make_tier_fn: Callable[
        [TieringOffloadingSpec, memoryview, threading.Lock], SecondaryTierManager
    ],
    alloc_tensor_fn: Callable[[int, int], torch.Tensor],
    tp1_spec: TieringOffloadingSpec,
    tp2_spec: TieringOffloadingSpec,
    manager_lock: threading.Lock,
    target_keys: list[OffloadKey],
    evict_keys: list[OffloadKey],
    expected: torch.Tensor,
) -> None:
    """Verify canonical blocks survive CPU eviction (promoted back on the same
    engine) and a cold-CPU restart at a different TP size."""
    chunk_bytes = tp1_spec.kv_bytes_per_chunk
    assert tp2_spec.kv_bytes_per_chunk == chunk_bytes

    def make_engine(spec: TieringOffloadingSpec):
        tensor = alloc_tensor_fn(2, chunk_bytes)
        mock_region = MagicMock()
        mock_region.create_kv_memoryview.return_value = memoryview(tensor.numpy())
        primary = CPUPrimaryTierOffloadingManager(num_chunks=2, mmap_region=mock_region)
        tier = make_tier_fn(spec, primary.get_kv_memoryview(), manager_lock)
        manager = TieringOffloadingManager(
            primary_tier=primary, secondary_tiers=[tier], lock=manager_lock
        )
        return tensor, primary, manager

    target_positions = positions_for(target_keys)
    evict_positions = positions_for(evict_keys)
    tensor1, primary1, manager1 = make_engine(tp1_spec)
    try:
        store_ctx = ReqContext(req_id="store-target")
        with manager1.lock:
            manager1.on_new_request(store_ctx)
            store_out = manager1.prepare_store(
                target_keys,
                target_positions,
                store_ctx,
                trigger=StoreTrigger.ON_COMPUTE,
            )
            assert store_out is not None
            assert isinstance(store_out.store_spec, CPULoadStoreSpec)
            tensor1[store_out.store_spec.block_ids] = expected
            manager1.complete_store(
                target_keys,
                target_positions,
                store_ctx,
                trigger=StoreTrigger.ON_COMPUTE,
            )
        _wait_tiering_idle(manager1)
        with manager1.lock:
            manager1.on_request_finished(store_ctx)

        # Fill the 2-chunk primary pool with newer keys so target_keys are evicted.
        evict_ctx = ReqContext(req_id="evict-primary")
        with manager1.lock:
            manager1.on_new_request(evict_ctx)
            evict_out = manager1.prepare_store(
                evict_keys,
                evict_positions,
                evict_ctx,
                trigger=StoreTrigger.ON_COMPUTE,
            )
            assert evict_out is not None
            assert isinstance(evict_out.store_spec, CPULoadStoreSpec)
            tensor1[evict_out.store_spec.block_ids] = 0xAA
            manager1.complete_store(
                evict_keys, evict_positions, evict_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
        _wait_tiering_idle(manager1)
        with manager1.lock:
            manager1.on_request_finished(evict_ctx)

        probe_ctx = ReqContext(req_id="after-eviction")
        with manager1.lock:
            assert [primary1.lookup(k, probe_ctx) for k in target_keys] == [
                LookupResult.MISS
            ] * len(target_keys)
            manager1.on_new_request(probe_ctx)
        _lookup_and_promote(manager1, target_keys, probe_ctx)
        with manager1.lock:
            load_spec1 = manager1.prepare_load(target_keys, target_positions, probe_ctx)
            assert isinstance(load_spec1, CPULoadStoreSpec)
            assert torch.equal(tensor1[load_spec1.block_ids], expected)
            manager1.complete_load(target_keys, probe_ctx)
            manager1.on_request_finished(probe_ctx)
    finally:
        manager1.shutdown()

    # Simulated restart with a different TP size and cold CPU pool.
    tensor2, primary2, manager2 = make_engine(tp2_spec)
    try:
        restart_ctx = ReqContext(req_id="tp2-restart")
        with manager2.lock:
            assert [primary2.lookup(k, restart_ctx) for k in target_keys] == [
                LookupResult.MISS
            ] * len(target_keys)
            manager2.on_new_request(restart_ctx)
        _lookup_and_promote(manager2, target_keys, restart_ctx)
        with manager2.lock:
            load_spec2 = manager2.prepare_load(
                target_keys, target_positions, restart_ctx
            )
            assert isinstance(load_spec2, CPULoadStoreSpec)
            assert torch.equal(tensor2[load_spec2.block_ids], expected)
            manager2.complete_load(target_keys, restart_ctx)
            manager2.on_request_finished(restart_ctx)
    finally:
        manager2.shutdown()


def make_store_job(job_id: int, num_keys: int) -> TieringTransferJob:
    keys = [make_offload_key(f"{job_id}-{i}".encode(), 0) for i in range(num_keys)]
    return TieringTransferJob(
        job_id=job_id,
        req_context=ReqContext(req_id=f"req{job_id}"),
        keys=keys,
        is_promotion=False,
        chunk_ids=np.arange(num_keys, dtype=np.int32),
    )


# With reads, 1,578 chunks yield through 473 held keys and reach the cap at 946.
_CASCADE_CHUNKS = 1578
CASCADE_SIZES = [
    (6,),
    (473,),
    (474,),
    (560,),
    (946,),
    pytest.param((1,) * 40 + (6,) * 40, id="small-jobs"),
]
_STEP = ScheduleEndContext(new_req_ids=[], preempted_req_ids=(), live_plan_req_ids=())
_READER = ReqContext(req_id="reader")
_WRITER = ReqContext(req_id="writer")


def make_cascade_primary(tmp_path: Path) -> CPUPrimaryTierOffloadingManager:
    """Give each key a real, page-aligned primary slot."""
    region = SharedOffloadRegion(
        engine_id="paced-cascade",
        num_chunks=_CASCADE_CHUNKS,
        rank=None,
        kv_bytes_per_chunk=mmap.PAGESIZE,
        cpu_page_size=mmap.PAGESIZE,
        unlink_owner=True,
        private=True,
        mmap_path=str(tmp_path / "primary"),
    )
    return CPUPrimaryTierOffloadingManager(
        num_chunks=_CASCADE_CHUNKS, mmap_region=region
    )


def run_store_cascade(
    manager: TieringOffloadingManager,
    sizes: tuple[int, ...],
    *,
    retry: bool = False,
    load_started: threading.Event | None = None,
) -> list[OffloadKey]:
    """Cascade one job per step under a held promotion or fresh RETRYs."""
    with manager.lock:
        manager.on_new_request(_READER)
        manager.on_new_request(_WRITER)
        if not retry:
            # Seed only the secondary so the manager has to promote this key.
            tier = manager.secondary_tiers[0]
            seed = make_store_job(-1, 1)
            [read_key] = seed.keys
            tier.submit_store(seed)
            tier.on_schedule_end(_STEP)
            tier.drain_jobs()
            [result] = tier.get_finished_jobs()
            assert result.success
            deadline = time.monotonic() + 5.0
            while manager.lookup(read_key, _READER) is LookupResult.RETRY:
                assert time.monotonic() < deadline
                manager.on_schedule_end(_STEP)
                time.sleep(0.001)
            assert (
                manager.commit_hits([read_key], positions_for([read_key]), _READER)
                is not None
            )
            manager.on_schedule_end(_STEP)
    if load_started is not None:
        assert load_started.wait(timeout=5.0)

    keys: list[OffloadKey] = []
    trigger = StoreTrigger.ON_COMPUTE
    for step in range(128):
        with manager.lock:
            if retry:
                probe = make_offload_key(f"probe-{step}".encode(), 0)
                assert manager.lookup(probe, _READER) is LookupResult.RETRY
            else:
                assert manager.lookup(read_key, _READER) is LookupResult.HIT_PENDING
            if step < len(sizes):
                batch = list(make_store_job(step, sizes[step]).keys)
                batch_positions = positions_for(batch)
                out = manager.prepare_store(
                    batch, batch_positions, _WRITER, trigger=trigger
                )
                assert out is not None and list(out.keys_to_store) == batch
                manager.complete_store(batch, batch_positions, _WRITER, trigger=trigger)
                assert manager.primary_tier.is_evictable(batch[0]) is False
                keys.extend(batch)
            manager.on_schedule_end(_STEP)
    return keys


def finish_store_cascade(
    manager: TieringOffloadingManager, keys: list[OffloadKey]
) -> None:
    """Stop reading and step until all jobs and their primary pins are gone."""
    deadline = time.monotonic() + 5.0
    while True:
        with manager.lock:
            manager.on_schedule_end(_STEP)
            if not manager.has_pending_work():
                break
        assert time.monotonic() < deadline
        time.sleep(0.001)
    with manager.lock:
        primary = manager.primary_tier
        assert all(primary.is_evictable(k) for k in keys)
        assert primary.get_num_available_chunks() == _CASCADE_CHUNKS
        manager.on_request_finished(_READER)
        manager.on_request_finished(_WRITER)

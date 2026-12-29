# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared fixtures and helpers for the tiering tests."""

import threading
import time
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.test_config import (
    _make_vllm_config,
)
from tests.v1.kv_connector.unit.offloading_connector.utils import make_kv_cache_group
from tests.v1.kv_connector.unit.utils import as_single_stage, gdn_spec
from tests.v1.kv_offload.conftest import positions_for
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.canonical_mapping import (
    gdn_canonical_mapping,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.tiering.base import SecondaryTierManager
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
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
    dcp_size: int = 1,
    blocks_per_chunk: int = 1,
    canonical: bool = True,
    layout: str = "LBNHC",
    total_kv_heads: int = 1,
    block_size: int = 64,
    head_size: int = 128,
) -> TieringOffloadingSpec:
    """Build a TieringOffloadingSpec for a GQA attention layer via
    build_offloading_config."""
    extra_config: dict[str, int | bool] = {
        "canonical_layout": canonical,
        "cpu_bytes_to_use": 1 << 20,
    }
    if blocks_per_chunk != 1:
        extra_config["blocks_per_chunk"] = blocks_per_chunk
    config = _make_vllm_config(
        tensor_parallel_size=tp_size,
        decode_context_parallel_size=dcp_size,
        extra_config=extra_config,
    )
    config.cache_config.block_size = block_size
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


_GDN_HF_CONFIG = SimpleNamespace(
    linear_num_key_heads=8,
    linear_num_value_heads=16,
    linear_key_head_dim=4,
    linear_value_head_dim=4,
    linear_conv_kernel_dim=4,
)


def _gdn_cache_spec(tp_size: int) -> MambaSpec:
    widths = (8 * 4 // tp_size, 8 * 4 // tp_size, 16 * 4 // tp_size)
    return gdn_spec(
        block_size=16,
        shapes=((sum(widths), 4), (16 // tp_size, 4, 4)),
        dtypes=(torch.float16, torch.float16),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )


def make_gdn_offloading_spec(tp_size: int) -> TieringOffloadingSpec:
    """Build a TieringOffloadingSpec for one GDN layer at `tp_size`.

    GDN canonical pages are rank-major at the writer's TP: the page is
    TP-independent in size but its byte layout depends on the TP that wrote
    it, and any TP dividing the head layout can re-map it via cross_tp_runs.
    """
    config = _make_vllm_config(
        tensor_parallel_size=tp_size,
        extra_config={"canonical_layout": True, "cpu_bytes_to_use": 1 << 20},
    )
    config.model_config.hf_text_config = _GDN_HF_CONFIG
    config.cache_config.kv_cache_layout = "LBNHC"
    cache_spec = _gdn_cache_spec(tp_size)
    kv_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["gdn"],
                cache_spec,
                MambaManager,
                MambaManager.config(enable_prefix_caching=True),
            )
        ],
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
            results = list(manager.lookup(keys, req_ctx))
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


def run_gdn_cross_tp_promotion(
    *,
    make_tier_fn: Callable[
        [TieringOffloadingSpec, memoryview, threading.Lock], SecondaryTierManager
    ],
    alloc_tensor_fn: Callable[[int, int], torch.Tensor],
    writer_tp: int,
    reader_tp: int,
    manager_lock: threading.Lock,
    target_keys: list[OffloadKey],
    expected: torch.Tensor,
) -> None:
    """Store GDN canonical pages at `writer_tp` and promote them at
    `reader_tp`.

    GDN canonical pages are rank-major at the writer's TP, so the promoting
    engine must learn that TP from the tier to load the page through the
    matching cross-TP copy plan.
    """
    from tests.v1.kv_offload.cpu.test_worker import load_canonical_pages

    writer_spec = make_gdn_offloading_spec(writer_tp)
    reader_spec = make_gdn_offloading_spec(reader_tp)
    chunk_bytes = writer_spec.kv_bytes_per_chunk
    assert reader_spec.kv_bytes_per_chunk == chunk_bytes

    def make_engine(spec: TieringOffloadingSpec):
        tensor = alloc_tensor_fn(2, chunk_bytes)
        mock_region = MagicMock()
        mock_region.create_kv_memoryview.return_value = memoryview(tensor.numpy())
        primary = CPUPrimaryTierOffloadingManager(num_chunks=2, mmap_region=mock_region)
        tier = make_tier_fn(spec, primary.get_kv_memoryview(), manager_lock)
        manager = TieringOffloadingManager(
            primary_tier=primary, secondary_tiers=[tier], lock=manager_lock
        )
        return tensor, manager

    positions = positions_for(target_keys)
    tensor1, manager1 = make_engine(writer_spec)
    try:
        store_ctx = ReqContext(req_id="gdn-store")
        with manager1.lock:
            manager1.on_new_request(store_ctx)
            store_out = manager1.prepare_store(
                target_keys, positions, store_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            assert store_out is not None
            assert isinstance(store_out.store_spec, CPULoadStoreSpec)
            tensor1[store_out.store_spec.block_ids] = expected
            manager1.complete_store(
                target_keys, positions, store_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
        _wait_tiering_idle(manager1)
        with manager1.lock:
            manager1.on_request_finished(store_ctx)
    finally:
        manager1.shutdown()

    tensor2, manager2 = make_engine(reader_spec)
    try:
        ctx = ReqContext(req_id="gdn-promote")
        with manager2.lock:
            manager2.on_new_request(ctx)
        _lookup_and_promote(manager2, target_keys, ctx)
        with manager2.lock:
            load_spec = manager2.prepare_load(target_keys, positions, ctx)
            assert isinstance(load_spec, CPULoadStoreSpec)
            assert load_spec.source_tps is not None
            assert load_spec.source_tps.tolist() == [writer_tp] * len(target_keys)
            assert torch.equal(tensor2[load_spec.block_ids], expected)

        # Unpack the writer snapshot independently of the worker's copy runs.
        # Each DS rank stores Q, K, V (four fp16 values per channel), then state.
        widths = (32 * 4 * 2, 32 * 4 * 2, 64 * 4 * 2, 16 * 4 * 4 * 2)
        snapshot = expected[:, : sum(widths)].view(len(target_keys), writer_tp, -1)
        parts = snapshot.split([w // writer_tp for w in widths], dim=2)
        cache_spec = _gdn_cache_spec(reader_tp)
        for rank in range(reader_tp):
            result = gdn_canonical_mapping(cache_spec, _GDN_HF_CONFIG, reader_tp, rank)
            assert result is not None
            mapping, _ = result
            pages = load_canonical_pages(tensor2, load_spec, mapping)
            actual = pages.split([w // reader_tp for w in widths], dim=1)
            for name, part, loaded in zip(("Q", "K", "V", "recurrent"), parts, actual):
                reference = part.flatten(1).chunk(reader_tp, dim=1)[rank]
                assert torch.equal(loaded, reference), (rank, name)

        with manager2.lock:
            manager2.complete_load(target_keys, ctx)
            manager2.on_request_finished(ctx)
    finally:
        manager2.shutdown()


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
            assert list(primary1.lookup(target_keys, probe_ctx)) == [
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
            assert list(primary2.lookup(target_keys, restart_ctx)) == [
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

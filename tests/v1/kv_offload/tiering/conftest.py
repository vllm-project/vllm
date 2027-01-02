# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared fixtures and helpers for the tiering tests."""

import threading
import time
from collections.abc import Callable
from dataclasses import replace
from unittest.mock import MagicMock

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.test_config import (
    _make_vllm_config,
)
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_gdn_spec,
    make_kv_cache_group,
)
from tests.v1.kv_connector.unit.utils import as_single_stage
from tests.v1.kv_offload.conftest import positions_for
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.canonical_mapping import (
    derive_canonical_mappings,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
)
from vllm.v1.core.single_type_kv_cache_manager import MambaManager, SlidingWindowManager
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
    sliding_window: int | None = None,
) -> TieringOffloadingSpec:
    """Build a GQA spec with an optional second, sliding-window group."""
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
    groups = [make_kv_cache_group(["layer"], cache_spec)]
    if sliding_window is not None:
        swa = SlidingWindowManager.layer_config(
            cache_spec, sliding_window=sliding_window
        )
        groups.append(make_kv_cache_group(["swa"], swa))
    kv_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )
    return TieringOffloadingSpec(
        build_offloading_config(config, as_single_stage(kv_config))
    )


def _gdn_config(tp: int, layout: str, window: int, padding: int = 0):
    config = _make_vllm_config(
        tensor_parallel_size=tp,
        extra_config={"canonical_layout": True, "cpu_bytes_to_use": 1 << 20},
    )
    config.cache_config.kv_cache_layout = "LBNHC"
    spec = make_gdn_spec(tp, layout, window, torch.float32)
    if padding:
        spec = replace(spec, page_size_padded=spec.page_size_bytes + padding)
    group = make_kv_cache_group(
        ["gdn"], spec, MambaManager, MambaManager.config(enable_prefix_caching=True)
    )
    cache = KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[group])
    return config, as_single_stage(cache)


def make_gdn_offloading_spec(
    tp: int, layout: str, window: int = 6, padding: int = 0
) -> TieringOffloadingSpec:
    return TieringOffloadingSpec(
        build_offloading_config(*_gdn_config(tp, layout, window, padding))
    )


def _check_gdn_load(
    rows: torch.Tensor,
    load_spec: CPULoadStoreSpec,
    snapshot: torch.Tensor,
    tp: int,
    layout: str,
) -> None:
    """Check each worker against slices of the original global state."""
    from tests.v1.kv_offload.cpu.test_worker import load_canonical_pages

    config, cache = _gdn_config(tp, layout, 6)
    size = (128 * 6 * 2 + 16 * 4 * 4 * 4) // tp
    raw = torch.empty((cache.num_blocks, 1, 1, size), dtype=torch.uint8)
    conv = snapshot[:, : 128 * 6 * 2].reshape(len(snapshot), 6, 128, 2)
    if layout == "ds":
        conv = conv.reshape(len(snapshot), 128, 6, 2).transpose(1, 2)
    state = snapshot[:, 128 * 6 * 2 : 128 * 6 * 2 + 16 * 4 * 4 * 4]
    for rank in range(tp):
        config.parallel_config.rank = rank
        mapping = derive_canonical_mappings(config, cache, {"gdn": raw})["gdn"]
        pages = load_canonical_pages(rows, load_spec, mapping, rank)
        parts = [
            part.chunk(tp, dim=2)[rank] for part in conv.split((32, 32, 64), dim=2)
        ]
        history = torch.cat(parts, dim=2)
        if layout == "ds":
            history = history.transpose(1, 2)
        reference = torch.cat((history.flatten(1), state.chunk(tp, dim=1)[rank]), dim=1)
        assert torch.equal(pages, reference), rank


@pytest.fixture(
    params=[
        pytest.param((1, 2, None, None), id="full"),
        pytest.param((1, 2, 128, None), id="full+swa-1to2"),
        pytest.param((2, 1, 128, None), id="full+swa-2to1"),
        pytest.param((2, 4, None, "ds"), id="gdn-ds-2to4"),
        pytest.param((4, 2, None, "ds"), id="gdn-ds-4to2"),
        pytest.param((2, 4, None, "sd"), id="gdn-sd-2to4"),
        pytest.param((4, 2, None, "sd"), id="gdn-sd-4to2"),
    ],
)
def cross_tp_restart(request):
    writer_tp, reader_tp, sliding_window, layout = request.param

    def spec(tp: int) -> TieringOffloadingSpec:
        if layout is not None:
            return make_gdn_offloading_spec(tp, layout)
        return make_gqa_offloading_spec(
            tp, total_kv_heads=4, sliding_window=sliding_window
        )

    writer, reader = spec(writer_tp), spec(reader_tp)
    if sliding_window is None:
        keys = [make_offload_key(h, 0) for h in (b"prefix-a", b"prefix-b")]
    else:
        # The same prefix has distinct KV bytes in the full and sliding groups.
        assert len(writer.config.groups) == len(reader.config.groups) == 2
        keys = [make_offload_key(b"prefix-a", group) for group in (0, 1)]
    return writer, reader, keys, layout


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


def run_eviction_and_cross_tp_restart_promotion(
    *,
    make_tier_fn: Callable[
        [TieringOffloadingSpec, memoryview, threading.Lock], SecondaryTierManager
    ],
    alloc_tensor_fn: Callable[[int, int], torch.Tensor],
    writer_spec: TieringOffloadingSpec,
    reader_spec: TieringOffloadingSpec,
    manager_lock: threading.Lock,
    target_keys: list[OffloadKey],
    evict_keys: list[OffloadKey],
    expected: torch.Tensor,
    gdn_layout: str | None = None,
) -> None:
    """Verify canonical blocks survive CPU eviction (promoted back on the same
    engine) and a cold-CPU restart at a different TP size."""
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
        return tensor, primary, manager

    target_positions = positions_for(target_keys)
    evict_positions = positions_for(evict_keys)
    tensor1, primary1, manager1 = make_engine(writer_spec)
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
    tensor2, primary2, manager2 = make_engine(reader_spec)
    try:
        restart_ctx = ReqContext(req_id="restart")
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
        if gdn_layout is not None:
            _check_gdn_load(
                tensor2,
                load_spec2,
                expected,
                reader_spec.config.parallel.tp_size,
                gdn_layout,
            )
        with manager2.lock:
            manager2.complete_load(target_keys, restart_ctx)
            manager2.on_request_finished(restart_ctx)
    finally:
        manager2.shutdown()

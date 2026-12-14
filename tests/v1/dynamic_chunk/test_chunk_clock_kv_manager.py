# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for chunk-clock KV cache tracking and block trimming."""

import torch

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.chunk_clock_kv_manager import (
    ChunkBoundTracker,
    ChunkClockKVManager,
    ChunkClockSlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheGroup,
)


def _make_full_manager(
    num_blocks: int = 32, block_size: int = 16
) -> tuple[ChunkClockKVManager, BlockPool, ChunkBoundTracker]:
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.bfloat16,
    )
    layer_cfg = ChunkClockKVManager.layer_config(spec)
    group = KVCacheGroup.from_layers({"layer.0": layer_cfg})
    pool = BlockPool(
        num_gpu_blocks=num_blocks,
        enable_caching=False,
        hash_block_size=block_size,
    )
    mgr = ChunkClockKVManager(
        kv_cache_group=group,
        block_pool=pool,
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=block_size,
        dcp_world_size=1,
    )
    tracker = ChunkBoundTracker()
    mgr.bind_tracker(tracker)
    return mgr, pool, tracker


def test_chunk_clock_prefill_reserve_and_trim_reclaims_blocks() -> None:
    mgr, pool, tracker = _make_full_manager(num_blocks=32, block_size=16)
    free_before = pool.get_num_free_blocks()

    # Reserve worst-case blocks for a 128-byte prefill slice (8 blocks).
    tracker.on_schedule_prefill("req-1", slice_bytes=128)
    blocks = mgr.allocate_new_blocks("req-1", num_tokens=128, num_tokens_main_model=128)
    assert len(blocks) == 8
    assert pool.get_num_free_blocks() == free_before - 8

    # Worker reports 24 committed chunks (~5.3x compression) with 1 in-flight step.
    tight_slots = tracker.on_step_settled(
        "req-1", committed_chunks=24, in_flight_steps=1
    )
    assert tight_slots == 25
    kept_ids = mgr.trim_to_chunks("req-1", tight_slots)
    assert kept_ids is not None
    assert len(kept_ids) == 2  # ceil(25 / 16) == 2
    assert pool.get_num_free_blocks() == free_before - 2

    # Decode allocates incrementally per committed chunk, not per byte.
    tracker.on_schedule_decode("req-1", in_flight_steps=1)
    assert (
        mgr.get_num_blocks_to_allocate(
            request_id="req-1",
            num_tokens=200,
            new_computed_blocks=(),
            total_computed_tokens=128,
            num_local_computed_tokens=128,
            num_tokens_main_model=200,
        )
        == 0
    )

    mgr.free("req-1")
    tracker.remove_request("req-1")
    assert pool.get_num_free_blocks() == free_before


def test_chunk_clock_sliding_window_recycles_by_chunk_count() -> None:
    spec = AttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.bfloat16,
    )
    layer_cfg = ChunkClockSlidingWindowManager.layer_config(spec, sliding_window=32)
    group = KVCacheGroup.from_layers({"layer.0": layer_cfg})
    pool = BlockPool(
        num_gpu_blocks=32,
        enable_caching=False,
        hash_block_size=16,
    )
    mgr = ChunkClockSlidingWindowManager(
        kv_cache_group=group,
        block_pool=pool,
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=16,
        dcp_world_size=1,
    )
    tracker = ChunkBoundTracker()
    mgr.bind_tracker(tracker)

    tracker.on_schedule_prefill("req-swa", slice_bytes=80)
    mgr.allocate_new_blocks("req-swa", num_tokens=80, num_tokens_main_model=80)
    tracker.on_step_settled("req-swa", committed_chunks=64, in_flight_steps=1)
    free_before_skip = pool.get_num_free_blocks()

    # Window is 32 chunks at committed_chunks=64, so leading blocks are skipped.
    mgr.remove_skipped_blocks("req-swa", processed_computed_tokens=300)
    assert pool.get_num_free_blocks() > free_before_skip
    assert "req-swa" in tracker.pending_overwrites

    mgr.free("req-swa")
    tracker.remove_request("req-swa")

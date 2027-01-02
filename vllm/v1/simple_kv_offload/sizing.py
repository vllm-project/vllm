# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared sizing helpers for SimpleCPUOffloadConnector."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.utils.math_utils import round_up

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import (
        KVCacheBlockSpan,
        KVCacheConfig,
        KVCacheMemory,
    )


def offload_capacity_blocks(
    capacity_bytes: int,
    bytes_per_block: int,
    shared_bytes_per_block: int = 0,
    world_size: int = 1,
) -> int:
    """Blocks that fit when each of `world_size` ranks has `capacity_bytes`
    and `shared_bytes_per_block` of every block are stored once for all ranks."""
    private_bytes_per_block = bytes_per_block - shared_bytes_per_block
    return (world_size * capacity_bytes) // (
        world_size * private_bytes_per_block + shared_bytes_per_block
    )


def num_offload_blocks(
    kv_cache_config: KVCacheConfig,
    capacity_bytes: int,
    shared_bytes_per_block: int = 0,
    world_size: int = 1,
) -> int:
    """How many blocks of the pipeline stage with the largest blocks fit in
    `capacity_bytes`."""
    return max(
        1,
        offload_capacity_blocks(
            capacity_bytes,
            kv_cache_config.max_stage_bytes_per_block,
            shared_bytes_per_block,
            world_size,
        ),
    )


def rank_shared_layer_bytes(
    kv_cache_config: KVCacheConfig, vllm_config: VllmConfig
) -> dict[str, int]:
    """Bytes per block of each layer whose KV every rank holds identically.

    Applies to tensor parallelism alone on one node with the multiprocessing
    executor, a layer-outermost layout and one KV cache group, because cache
    groups overlay each other in memory. The result comes from the specs, so
    the scheduler, whose config places no tensors, matches the workers.
    """
    from vllm.v1.kv_cache_interface import AttentionSpec

    parallel_config = vllm_config.parallel_config
    groups = kv_cache_config.kv_cache_groups
    if (
        parallel_config.tensor_parallel_size == 1
        or parallel_config.world_size != parallel_config.tensor_parallel_size
        or parallel_config.prefill_context_parallel_size > 1
        or parallel_config.decode_context_parallel_size > 1
        or parallel_config.distributed_executor_backend != "mp"
        or parallel_config.nnodes_within_dp != 1
        or len(groups) != 1
        or groups[0].host_resident
        or vllm_config.cache_config.get_resolved_kv_cache_layout().is_block_outermost
    ):
        return {}
    return {
        name: round_up(spec.page_size_bytes, spec.get_block_stride_alignment())
        for name, spec in groups[0].kv_cache_specs.items()
        if isinstance(spec, AttentionSpec) and spec.max_tp_shards == 1
    }


def rank_shared_segments(
    memory: KVCacheMemory, shared_layers: dict[str, int]
) -> set[KVCacheBlockSpan]:
    """The segments that hold `shared_layers`. Raises if another layer uses one
    of them, or if they do not add up to the bytes per block that
    `rank_shared_layer_bytes` counted."""
    shared: set[KVCacheBlockSpan] = set()
    private: set[KVCacheBlockSpan] = set()
    for name, spans in memory.layer_spans.items():
        (shared if name in shared_layers else private).update(
            span._replace(length=span.block_stride) for span in spans
        )
    placed_bytes = sum(s.block_stride for s in memory.segments if s in shared)
    if shared & private or placed_bytes != sum(shared_layers.values()):
        raise ValueError(
            "share_replicated_regions: the KV cache placement does not keep the "
            f"replicated layers {list(shared_layers)} in regions of their own; "
            "unset share_replicated_regions."
        )
    return shared

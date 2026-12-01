# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared sizing helpers for SimpleCPUOffloadConnector."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig


def num_offload_blocks(
    kv_cache_config: KVCacheConfig, capacity_bytes: int, bytes_per_block: int
) -> int:
    """How many blocks of the pipeline stage with the largest blocks fit in
    `capacity_bytes`; without `pipeline_stages`, blocks of `bytes_per_block`."""
    stages = kv_cache_config.whole_model.pipeline_stages
    largest = max((stage.bytes_per_block for stage in stages), default=bytes_per_block)
    return max(1, capacity_bytes // largest)


def gpu_bytes_per_block(gpu_config: KVCacheConfig) -> int:
    """GPU KV cache bytes per block of the pipeline stage with the largest
    blocks; without `pipeline_stages`, of this config's tensors."""
    if stages := gpu_config.whole_model.pipeline_stages:
        return max(stage.bytes_per_block for stage in stages)
    assert len(gpu_config.kv_cache_tensors) > 0
    # Every KVCacheTensor describes placement within the same backing allocation,
    # so its size is the total GPU KV cache size.
    return gpu_config.kv_cache_tensors[0].size // gpu_config.num_blocks

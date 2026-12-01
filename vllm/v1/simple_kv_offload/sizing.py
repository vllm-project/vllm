# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared sizing helpers for SimpleCPUOffloadConnector."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig


def num_offload_blocks(kv_cache_config: KVCacheConfig, capacity_bytes: int) -> int:
    """How many blocks of the pipeline stage with the largest blocks fit in
    `capacity_bytes`."""
    return max(1, capacity_bytes // gpu_bytes_per_block(kv_cache_config))


def gpu_bytes_per_block(gpu_config: KVCacheConfig) -> int:
    """GPU KV cache bytes per block of the pipeline stage with the largest
    blocks."""
    assert gpu_config.pipeline is not None
    return max(stage.bytes_per_block for stage in gpu_config.pipeline.stages)

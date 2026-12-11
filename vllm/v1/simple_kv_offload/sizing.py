# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared sizing helpers for SimpleCPUOffloadConnector."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig


def slab_bytes(kv_cache_config: KVCacheConfig) -> int:
    """Bytes of a KV cache slab on this rank, which a CPU slab mirrors."""
    # Every KVCacheTensor is placed in the same backing allocation.
    return kv_cache_config.kv_cache_tensors[0].size // kv_cache_config.num_blocks


def num_offload_slabs(
    kv_cache_config: KVCacheConfig, capacity_bytes: int, requested: int | None = None
) -> int:
    """How many slabs of the pipeline stage with the largest slabs fit in
    `capacity_bytes`; without `pipeline_stages`, slabs of this rank. A
    `requested` count must fit this rank."""
    local_bytes = slab_bytes(kv_cache_config)
    if requested is None:
        largest = max(
            (stage.bytes_per_block for stage in kv_cache_config.pipeline_stages),
            default=local_bytes,
        )
        return max(1, capacity_bytes // largest)
    local_capacity = capacity_bytes // local_bytes
    if type(requested) is not int or not 0 < requested <= local_capacity:
        raise ValueError(
            f"num_cpu_blocks={requested!r} must be between 1 and "
            f"local offload capacity {local_capacity}"
        )
    return requested

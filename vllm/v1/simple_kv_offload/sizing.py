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
    assert kv_cache_config.pipeline is not None
    return max(1, capacity_bytes // kv_cache_config.pipeline.max_bytes_per_block)

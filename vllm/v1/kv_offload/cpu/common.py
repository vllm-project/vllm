# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from vllm.utils.math_utils import cdiv
from vllm.v1.kv_offload.base import BlockIDsLoadStoreSpec, ConfigInfo
from vllm.v1.kv_offload.config import OffloadingConfig


class CPUOffloadingMetrics:
    STORES_SKIPPED = "vllm:kv_offload_stores_skipped"
    CPU_CACHE_USAGE_PERC = "vllm:kv_offload_cpu_cache_usage_perc"
    CPU_ALLOCATION_SIZE = "vllm:kv_offload_cpu_allocation_size"
    CPU_CACHE_WRITE_USAGE_PERC = "vllm:kv_offload_cpu_cache_write_usage_perc"
    CPU_CACHE_READ_USAGE_PERC = "vllm:kv_offload_cpu_cache_read_usage_perc"
    CPU_CACHE_RETAINED_PERC = "vllm:kv_offload_cpu_cache_retained_perc"
    CPU_CACHE_RESIDENT_PERC = "vllm:kv_offload_cpu_cache_resident_perc"
    HINT_ACTIONS = "vllm:kv_offload_hint_actions"
    HINT_KEYS = "vllm:kv_offload_hint_keys"
    CPU_CHUNK_IDLE_BEFORE_EVICT = "vllm:kv_offload_cpu_chunk_idle_before_evict_seconds"
    CPU_CHUNK_LIFETIME = "vllm:kv_offload_cpu_chunk_lifetime_seconds"
    CPU_CHUNK_EVICTIONS = "vllm:kv_offload_cpu_chunk_evictions"
    CPU_CHUNK_TIME_TO_FIRST_DEMAND = (
        "vllm:kv_offload_cpu_chunk_time_to_first_demand_seconds"
    )


# Declares `block_ids` for serializers. `init=False` uses the explicit
# constructor, which converts the IDs to an int32 array. `eq=False` because a
# generated `__eq__` cannot compare arrays.
@dataclass(init=False, eq=False)
class CPULoadStoreSpec(BlockIDsLoadStoreSpec):
    """Spec for loading/storing KV chunks to/from CPU memory.

    The block_ids field holds chunk indices into the
    CPU cache (not GPU block IDs). The chunk_ids alias exposes
    the same array under the name used by the tiering layer.
    `source_tps` aligns with those chunks: 0 means this worker's own
    canonical layout, and a positive value names the TP that wrote the
    canonical page into the chunk (cross-TP canonical load).
    """

    block_ids: np.ndarray
    source_tps: np.ndarray | None = None

    def __init__(
        self,
        block_ids: list[int],
        source_tps: list[int] | np.ndarray | None = None,
    ) -> None:
        super().__init__(block_ids)
        if source_tps is not None:
            source_tps = np.asarray(source_tps, dtype=np.int32)
            if source_tps.shape != self.block_ids.shape:
                raise ValueError("source_tps must align with block_ids")
        self.source_tps = source_tps

    @property
    def chunk_ids(self) -> np.ndarray:
        return self.block_ids

    def select_chunks(self, indices: Sequence[int]) -> "CPULoadStoreSpec":
        selected = list(indices)
        return CPULoadStoreSpec(
            self.chunk_ids[selected].tolist(),
            None if self.source_tps is None else self.source_tps[selected],
        )


@dataclass(frozen=True, slots=True)
class CPUOffloadingInfo(ConfigInfo):
    """Static facts about the CPU offload tier."""

    # Chunk slots in the tier. Chunks, not GPU blocks.
    cpu_num_chunks: int
    # GPU blocks for each chunk.
    cpu_blocks_per_chunk: int
    # Size of the tier in bytes, including chunk padding.
    cpu_kv_cache_size_bytes: int
    # KV tokens the tier holds for requests of max_model_len tokens. None
    # when max_model_len is not known.
    cpu_kv_cache_size_tokens: int | None

    @classmethod
    def from_config(
        cls, config: OffloadingConfig, num_chunks: int, kv_bytes_per_chunk: int
    ) -> "CPUOffloadingInfo":
        return cls(
            cpu_num_chunks=num_chunks,
            cpu_blocks_per_chunk=config.cache.blocks_per_chunk,
            cpu_kv_cache_size_bytes=num_chunks * kv_bytes_per_chunk,
            cpu_kv_cache_size_tokens=_kv_cache_size_tokens(config, num_chunks),
        )


def _kv_cache_size_tokens(config: OffloadingConfig, num_chunks: int) -> int | None:
    """KV tokens the tier holds at max_model_len, like GPU kv_cache_size_tokens."""
    max_model_len = config.model.max_model_len
    if max_model_len <= 0 or not config.groups:
        return None
    chunks_per_request = 0
    for group in config.groups:
        group_chunks = cdiv(
            max_model_len, group.tokens_per_block * config.cache.blocks_per_chunk
        )
        if group.sliding_window_size_in_chunks is not None:
            group_chunks = min(group_chunks, group.sliding_window_size_in_chunks)
        chunks_per_request += group_chunks
    return num_chunks * max_model_len // chunks_per_request

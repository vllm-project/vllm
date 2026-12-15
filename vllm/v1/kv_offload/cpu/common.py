# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass
from fractions import Fraction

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


class CPULoadStoreSpec(BlockIDsLoadStoreSpec):
    """Spec for loading/storing KV chunks to/from CPU memory.

    The inherited block_ids field holds CPU slot IDs. A packed slot ID is
    interpreted using its KV group's slots per slab. The tiering layer uses
    the chunk_ids alias with one slot per row.
    """

    @property
    def chunk_ids(self) -> np.ndarray:
        return self.block_ids


@dataclass(frozen=True, slots=True)
class CPUOffloadingInfo(ConfigInfo):
    """Static facts about the CPU offload tier."""

    # Maximum chunk slots in the tier across the configured size classes.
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
        cls,
        config: OffloadingConfig,
        num_chunks: int,
        kv_bytes_per_chunk: int,
        slots_per_row: tuple[int, ...] = (),
    ) -> "CPUOffloadingInfo":
        return cls(
            cpu_num_chunks=num_chunks * max(slots_per_row, default=1),
            cpu_blocks_per_chunk=config.cache.blocks_per_chunk,
            cpu_kv_cache_size_bytes=num_chunks * kv_bytes_per_chunk,
            cpu_kv_cache_size_tokens=_kv_cache_size_tokens(
                config, num_chunks, slots_per_row
            ),
        )


def _kv_cache_size_tokens(
    config: OffloadingConfig, num_rows: int, slots_per_row: tuple[int, ...] = ()
) -> int | None:
    """KV tokens the tier holds at max_model_len, like GPU kv_cache_size_tokens."""
    max_model_len = config.model.max_model_len
    if max_model_len <= 0 or not config.groups:
        return None
    rows_per_request = Fraction()
    for i, group in enumerate(config.groups):
        group_chunks = cdiv(
            max_model_len, group.tokens_per_block * config.cache.blocks_per_chunk
        )
        if group.sliding_window_size_in_chunks is not None:
            group_chunks = min(group_chunks, group.sliding_window_size_in_chunks)
        rows_per_request += Fraction(
            group_chunks, slots_per_row[i] if slots_per_row else 1
        )
    return num_rows * max_model_len // rows_per_request

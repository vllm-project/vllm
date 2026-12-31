# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from vllm.utils.math_utils import cdiv
from vllm.v1.kv_offload.base import BlockIDsLoadStoreSpec, ConfigInfo
from vllm.v1.kv_offload.config import OffloadingConfig, OffloadingGroupConfig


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
    CPU_LEASE_TIME_TO_NEXT_REQUEST = (
        "vllm:kv_offload_cpu_lease_time_to_next_request_seconds"
    )
    CPU_LEASE_EXPIRATIONS = "vllm:kv_offload_cpu_lease_expirations"


# Declares the fields for serializers. `init=False` keeps the constructor
# below, which converts the IDs to int32 arrays. `eq=False` because a
# generated `__eq__` cannot compare arrays.
@dataclass(init=False, eq=False)
class CPULoadStoreSpec(BlockIDsLoadStoreSpec):
    """Spec for loading/storing KV chunks to/from CPU memory.

    The block_ids field holds chunk indices into the
    CPU cache (not GPU block IDs). The chunk_ids alias exposes
    the same array under the name used by the tiering layer. Mixed CPU layouts
    additionally carry one slot index per rank and key; replicated keys repeat
    the same index across ranks.
    """

    block_ids: np.ndarray
    rank_chunk_ids: np.ndarray | None

    def __init__(
        self, block_ids: list[int], rank_chunk_ids: list[list[int]] | None = None
    ):
        super().__init__(block_ids)
        self.rank_chunk_ids = (
            np.array(rank_chunk_ids, dtype=np.int32)
            if rank_chunk_ids is not None
            else None
        )

    @property
    def chunk_ids(self) -> np.ndarray:
        return self.block_ids

    def select_chunks(self, indices: Sequence[int]) -> "CPULoadStoreSpec":
        indices = list(indices)
        return CPULoadStoreSpec(
            self.chunk_ids[indices].tolist(),
            rank_chunk_ids=(
                self.rank_chunk_ids[:, indices].tolist()
                if self.rank_chunk_ids is not None
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class GroupSlotLayout:
    """Where a key of one group keeps its KV in a mixed CPU layout.

    The key owns `num_slots` slots. Rank r stores its copy in the key's slot
    `rank_slot_ids[r]`, at byte `rank_offsets[r]` of that slot.
    """

    num_slots: int
    rank_slot_ids: tuple[int, ...]
    rank_offsets: tuple[int, ...]


def get_group_slot_layouts(
    groups: Sequence[OffloadingGroupConfig],
    world_size: int,
    slot_bytes: int,
    blocks_per_chunk: int,
) -> dict[int, GroupSlotLayout]:
    """Lay out each group of a mixed layout in slots of `slot_bytes` bytes.

    A replicated group uses one slot that every rank shares. A split group
    packs as many rank slices into each slot as fit.
    """
    layouts: dict[int, GroupSlotLayout] = {}
    for group in groups:
        if group.replicated_layout:
            layouts[group.group_id] = GroupSlotLayout(
                1, (0,) * world_size, (0,) * world_size
            )
            continue
        slice_bytes = group.kv_bytes_per_block * blocks_per_chunk
        assert slice_bytes > 0
        slices_per_slot = max(1, slot_bytes // slice_bytes)
        ranks = range(world_size)
        layouts[group.group_id] = GroupSlotLayout(
            num_slots=cdiv(world_size, slices_per_slot),
            rank_slot_ids=tuple(rank // slices_per_slot for rank in ranks),
            rank_offsets=tuple(rank % slices_per_slot * slice_bytes for rank in ranks),
        )
    return layouts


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
        cls,
        config: OffloadingConfig,
        num_chunks: int,
        kv_bytes_per_chunk: int,
        group_slot_layouts: Mapping[int, GroupSlotLayout] | None = None,
    ) -> "CPUOffloadingInfo":
        return cls(
            cpu_num_chunks=num_chunks,
            cpu_blocks_per_chunk=config.cache.blocks_per_chunk,
            cpu_kv_cache_size_bytes=num_chunks * kv_bytes_per_chunk,
            cpu_kv_cache_size_tokens=_kv_cache_size_tokens(
                config, num_chunks, group_slot_layouts
            ),
        )


def _kv_cache_size_tokens(
    config: OffloadingConfig,
    num_chunks: int,
    group_slot_layouts: Mapping[int, GroupSlotLayout] | None = None,
) -> int | None:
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
        layout = (group_slot_layouts or {}).get(group.group_id)
        chunks_per_request += group_chunks * (layout.num_slots if layout else 1)
    return num_chunks * max_model_len // chunks_per_request

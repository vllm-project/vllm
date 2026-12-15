# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared sizing helpers for SimpleCPUOffloadConnector."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from vllm.utils.math_utils import round_up

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup


class DiskLayout:
    """Place each group's aligned slots inside a common disk slab."""

    def __init__(self, groups: Sequence[KVCacheGroup], use_page_cache: bool):
        self.blocks_per_slab = [group.blocks_per_slab for group in groups]
        alignment = 1 if use_page_cache else 4096
        self.slot_bytes = [round_up(g.page_size_bytes, alignment) for g in groups]
        self.slab_bytes = max(
            k * size for k, size in zip(self.blocks_per_slab, self.slot_bytes)
        )

    def file_range(self, block_id: int, group_id: int) -> tuple[int, int]:
        """Return the file offset and transfer length in bytes."""
        slab, slot = divmod(block_id, self.blocks_per_slab[group_id])
        size = self.slot_bytes[group_id]
        return slab * self.slab_bytes + slot * size, size


def num_offload_slabs(
    kv_cache_config: KVCacheConfig,
    capacity_bytes: int,
    requested: int | None = None,
    *,
    disk: bool = False,
    use_page_cache: bool = False,
) -> int:
    """How many slabs of the pipeline stage with the largest slabs fit in
    `capacity_bytes`; without `pipeline_stages`, slabs of this rank. A
    `requested` count must fit this rank."""
    config = kv_cache_config
    if disk:
        sizes = [
            DiskLayout(config.stage_groups(stage.layers), use_page_cache).slab_bytes
            for stage in config.pipeline_stages
            if config.global_kv_cache_groups
        ] or [DiskLayout(config.kv_cache_groups, use_page_cache).slab_bytes]
    elif config.pipeline_stages:
        sizes = [config.max_stage_bytes_per_block]
    else:
        sizes = [config.kv_cache_tensors[0].size // config.num_blocks]
    local_capacity = capacity_bytes // max(sizes)
    if requested is None:
        if local_capacity < 1:
            raise ValueError("Offload capacity cannot hold one slab.")
        return local_capacity
    if type(requested) is not int or not 0 < requested <= local_capacity:
        raise ValueError(
            f"num_cpu_blocks={requested!r} must be between 1 and "
            f"local offload capacity {local_capacity}"
        )
    return requested

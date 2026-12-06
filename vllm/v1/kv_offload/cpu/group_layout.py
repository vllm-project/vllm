# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU row layout that keeps TP-replicated groups once per row."""

from collections.abc import Sequence
from dataclasses import dataclass

from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec
from vllm.v1.kv_offload.config import OffloadingGroupConfig


@dataclass(frozen=True)
class GroupedCPUOffloadLayout:
    groups: tuple[OffloadingGroupConfig, ...]
    world_size: int
    blocks_per_chunk: int
    alignment: int

    def __post_init__(self) -> None:
        if (
            not self.groups
            or self.world_size < 1
            or self.blocks_per_chunk < 1
            or self.alignment < 1
            or any(group.worker_payload_bytes <= 0 for group in self.groups)
        ):
            raise ValueError("Per-group CPU rows require positive payloads and sizes")

    @property
    def row_bytes(self) -> int:
        size = (
            max(
                group.worker_payload_bytes
                * (1 if group.tp_replicated else self.world_size)
                for group in self.groups
            )
            * self.blocks_per_chunk
        )
        return (size + self.alignment - 1) // self.alignment * self.alignment

    def rank_offset(self, group_idx: int, rank: int) -> int:
        if not 0 <= rank < self.world_size:
            raise ValueError("Rank is outside the CPU row")
        group = self.groups[group_idx]
        return (0 if group.tp_replicated else rank) * (
            group.worker_payload_bytes * self.blocks_per_chunk
        )

    def is_writer(self, group_idx: int, rank: int) -> bool:
        return not self.groups[group_idx].tp_replicated or rank == 0


def attention_group_is_replicated(
    specs: Sequence[KVCacheSpec], total_kv_heads: int
) -> bool:
    """Whether every TP rank holds the same KV for all specs."""
    return bool(specs) and all(
        isinstance(spec, AttentionSpec)
        and (
            spec.max_tp_shards == 1
            or (spec.max_tp_shards is None and spec.num_kv_heads == total_kv_heads == 1)
        )
        for spec in specs
    )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlash grouped-query head ownership for tensor parallel draft layers."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import lcm

import torch


@dataclass(frozen=True)
class DFlashKVLayout:
    query_heads: int
    checkpoint_heads: int
    tp_size: int

    def __post_init__(self) -> None:
        if min(self.tp_size, self.query_heads, self.checkpoint_heads) <= 0:
            raise ValueError("DFlash head counts and TP must be positive")
        if self.query_heads % self.tp_size or self.query_heads % self.checkpoint_heads:
            raise ValueError("DFlash query heads must be divisible by TP and KV heads")

    @property
    def projection_heads(self) -> int:
        # Keep QKVParallelLinear's native replication when TP is a multiple
        # of the KV count. Otherwise use the smallest equally shardable layout.
        if self.tp_size % self.checkpoint_heads == 0:
            return self.checkpoint_heads
        return lcm(self.checkpoint_heads, self.tp_size)

    @property
    def local_heads(self) -> int:
        return max(1, self.projection_heads // self.tp_size)

    def local_kv(self, weight: torch.Tensor, rank: int, dim: int) -> torch.Tensor:
        """Select complete heads in query order without expanding all ranks."""
        if not 0 <= rank < self.tp_size or dim <= 0:
            raise ValueError("Invalid DFlash TP rank or head dimension")
        if weight.shape[0] != self.checkpoint_heads * dim:
            raise ValueError("Unexpected DFlash KV projection size")
        copies = self.local_heads * self.tp_size // self.checkpoint_heads
        start = rank * self.local_heads
        # Adjacent ranks can share a checkpoint head. Only the rank's own
        # rows are materialized, including repeated heads within this rank.
        return torch.cat(
            [
                weight.narrow(0, (start + i) // copies * dim, dim)
                for i in range(self.local_heads)
            ]
        )

    def load_qkv(
        self,
        param: torch.Tensor,
        weight: torch.Tensor,
        loaded_shard_id: str | None = None,
        *,
        rank: int,
        dim: int,
        original: Callable,
        copy_weight: Callable,
    ) -> None:
        """Handle separate projections or a packed [Q, K, V] weight or bias."""
        q_rows = self.query_heads * dim
        kv_rows = self.checkpoint_heads * dim
        if loaded_shard_id is None:
            if weight.shape[0] != q_rows + 2 * kv_rows:
                raise ValueError("Unexpected packed DFlash QKV projection size")
            for shard, part in zip(
                ("q", "k", "v"), weight.split((q_rows, kv_rows, kv_rows)), strict=True
            ):
                self.load_qkv(
                    param,
                    part,
                    shard,
                    rank=rank,
                    dim=dim,
                    original=original,
                    copy_weight=copy_weight,
                )
            return
        if loaded_shard_id == "q":
            original(param, weight, "q")
            return
        if loaded_shard_id not in ("k", "v"):
            raise ValueError(f"Unexpected DFlash projection {loaded_shard_id}")
        rows = self.local_heads * dim
        offset = q_rows // self.tp_size + (rows if loaded_shard_id == "v" else 0)
        dst = param.data.narrow(0, offset, rows)
        src = self.local_kv(weight, rank, dim)
        if dst.shape != src.shape:
            raise ValueError("DFlash local KV projection shape mismatch")
        copy_weight(dst, src)


def draft_kv_group_indices(
    layer_names: Sequence[str],
    group_ids: Sequence[int],
    groups: Sequence[Sequence[str]],
) -> list[int]:
    """Map ordered draft layers to compact context slot rows, not global group IDs."""
    requested = set(layer_names)
    rows: dict[str, int] = {}
    for row, gid in enumerate(group_ids):
        for name in groups[gid]:
            if name not in requested:
                continue
            if name in rows:
                raise ValueError(f"Multiple active draft KV groups for {name}")
            rows[name] = row
    missing = requested.difference(rows)
    if missing:
        raise ValueError(f"Missing draft KV groups for {sorted(missing)}")
    return [rows[name] for name in layer_names]

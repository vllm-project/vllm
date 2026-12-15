# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import NamedTuple

NVFP4_GROUP_SIZE = 16


@dataclass(frozen=True)
class NvFp4GemmConfig:
    group_tile_m: int = 16
    group_tile_n: int = 64
    stage_k: int = 64
    waves_per_group_m: int = 1
    waves_per_group_n: int = 2
    traversal_group_m: int = 1
    split_k: int = 1
    wave_groups_m: int = 1
    wave_groups_n: int = 1
    k_unroll: int = 2
    right_cache_modifier: int = 0
    left_cache_modifier: int = 0
    left_in_registers: bool = True
    right_in_registers: bool = False
    lds_mode: str = "padding"
    lanes_per_column: int = 0
    workgroup_split_k: int = 1
    palette_in_lds: bool = False
    paired_weight_loads: bool = False
    packed_stage_offset: bool = False
    scale_cache_modifier: int | None = None
    lds_stages: int = 1

    def __post_init__(self) -> None:
        if self.lds_mode not in ("baseline", "padding", "swizzle"):
            raise ValueError("lds_mode must be baseline, padding, or swizzle")
        if self.lds_stages not in (1, 2):
            raise ValueError("lds_stages must be 1 or 2")

    @property
    def group_threads(self) -> int:
        return 32 * self.waves_per_group_m * self.waves_per_group_n

    @property
    def block_m(self) -> int:
        return self.group_tile_m * self.wave_groups_m

    @property
    def block_n(self) -> int:
        return self.group_tile_n * self.wave_groups_n


@dataclass(frozen=True)
class NvFp4RowSplitConfig:
    split_row: int
    bulk: NvFp4GemmConfig
    tail: NvFp4GemmConfig


class Schedule(NamedTuple):
    config: NvFp4GemmConfig | NvFp4RowSplitConfig | None
    chunk_rows: int = 0
    batched: bool = False

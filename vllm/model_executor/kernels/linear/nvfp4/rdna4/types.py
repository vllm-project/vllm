# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Schedule types for RDNA 4 NVFP4 projections."""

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
    workgroup_split_k: int = 1
    lds_buffers: int = 1

    @property
    def group_threads(self) -> int:
        return 32 * self.waves_per_group_m * self.waves_per_group_n

    @property
    def block_m(self) -> int:
        return self.group_tile_m * self.wave_groups_m

    @property
    def block_n(self) -> int:
        return self.group_tile_n * self.wave_groups_n

    def output_groups(self, m: int, n: int) -> int:
        blocks_m = (m + self.block_m - 1) // self.block_m
        blocks_n = (n + self.block_n - 1) // self.block_n
        return blocks_m * blocks_n * self.wave_groups_m * self.wave_groups_n


@dataclass(frozen=True)
class NvFp4RowSplitConfig:
    split_row: int
    bulk: NvFp4GemmConfig
    tail: NvFp4GemmConfig


class NvFp4DotConfig(NamedTuple):
    width: int
    columns: int
    prefetch: bool


class NvFp4ShortWmmaConfig(NamedTuple):
    width: int
    columns: int
    paired: bool
    small_rows: int


class NvFp4WmmaSchedule(NamedTuple):
    tile: NvFp4GemmConfig | NvFp4RowSplitConfig
    quant_width: int
    chunk_rows: tuple[int, ...]

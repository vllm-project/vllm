# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import NamedTuple

NVFP4_GROUP_SIZE = 16


@dataclass(frozen=True)
class _BaseGemmConfig:
    group_tile_m: int = 16
    group_tile_n: int = 64
    stage_k: int = 64
    waves_per_group_n: int = 2
    k_unroll: int = 2
    right_cache_modifier: int = 0
    left_cache_modifier: int = 0


@dataclass(frozen=True, kw_only=True)
class NvFp4DotConfig(_BaseGemmConfig):
    lanes_per_column: int
    scale_cache_modifier: int | None = None


@dataclass(frozen=True)
class NvFp4WmmaConfig(_BaseGemmConfig):
    waves_per_group_m: int = 1
    traversal_group_m: int = 1
    split_k: int = 1
    wave_groups_m: int = 1
    wave_groups_n: int = 1
    left_in_registers: bool = True
    right_in_registers: bool = False
    lds_mode: str = "padding"
    workgroup_split_k: int = 1
    palette_in_lds: bool = False
    packed_stage_offset: bool = False
    lds_stages: int = 1

    def __post_init__(self) -> None:
        if self.lds_mode not in ("baseline", "padding", "swizzle"):
            raise ValueError("lds_mode must be baseline, padding, or swizzle")
        if self.lds_stages not in (1, 2):
            raise ValueError("lds_stages must be 1 or 2")

    @property
    def group_threads(self) -> int:
        return 32 * self.waves_per_group_m * self.waves_per_group_n

    def weight_groups_per_load(self, n: int, k: int) -> int:
        """Choose a K16 or K32 copy for each lane staging B in LDS."""
        rows, cols = self.group_tile_m, self.group_tile_n
        pair_k = 2 * NVFP4_GROUP_SIZE
        partition = self.stage_k * self.k_unroll * self.split_k * self.workgroup_split_k
        # Each 128-bit copy stays within one column. Require a whole
        # number of copy rounds per wave group, including local K splits.
        if (
            self.right_in_registers
            or self.stage_k % pair_k
            or (cols * (self.stage_k // pair_k)) % self.group_threads
            or n % self.block_n
            or k % partition
        ):
            return 1

        # Keep the narrow copy for eight-way local reductions and
        # split K128 tiles. The latter have little work per partition.
        if self.workgroup_split_k == 8:
            return 1
        if self.stage_k == 128:
            # Only widen uncached tiles in the measured crossover range.
            wide = self.palette_in_lds or 4096 <= k <= 16384
            return 2 if self.split_k == 1 and wide else 1
        if self.stage_k == 32:
            return 2 if cols != 64 or self.palette_in_lds else 1

        # Six row fragments per wave spill at these deep K strides on gfx1151.
        if (
            rows == 96
            and cols == 32
            and k >= 10240
            and k % 1024 == 0
            and k % 8192 >= 2048
        ):
            return 1
        # Taller K64 tiles need more accumulator registers. Widen the
        # loads on the cached and long-prefill paths that amortize them.
        if rows >= 128:
            if cols == 32:
                return 2 if self.palette_in_lds and k > 2048 else 1
            if cols == 64:
                long_grid = self.traversal_group_m > 1 and self.split_k == 1
                return 2 if long_grid and (self.palette_in_lds or k > 4096) else 1
            return 2 if self.palette_in_lds or self.lds_mode == "swizzle" else 1
        if cols == 16:
            return 2 if self.palette_in_lds else 1
        if cols == 32 and rows <= 32:
            return 2 if self.packed_stage_offset else 1
        return 2 if self.left_in_registers and cols <= 64 and rows != 32 else 1

    @property
    def block_m(self) -> int:
        return self.group_tile_m * self.wave_groups_m

    @property
    def block_n(self) -> int:
        return self.group_tile_n * self.wave_groups_n


NvFp4GemmConfig = NvFp4WmmaConfig | NvFp4DotConfig


@dataclass(frozen=True)
class NvFp4RowSplitConfig:
    split_row: int
    bulk: NvFp4GemmConfig
    tail: NvFp4GemmConfig


class Schedule(NamedTuple):
    config: NvFp4GemmConfig | NvFp4RowSplitConfig | None
    chunk_rows: int = 0
    batched: bool = False

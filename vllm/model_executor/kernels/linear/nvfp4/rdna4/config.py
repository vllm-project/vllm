# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Initial FP8 WMMA schedules for RDNA 4."""

from dataclasses import dataclass
from functools import lru_cache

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


@dataclass(frozen=True)
class NvFp4RowSplitConfig:
    split_row: int
    bulk: NvFp4GemmConfig
    tail: NvFp4GemmConfig


@lru_cache(maxsize=512)
def select_schedule(m: int, n: int, k: int) -> NvFp4GemmConfig | NvFp4RowSplitConfig:
    """Use register tiles for decode and share decoded panels during prefill."""
    if k <= 64 and m > 16:
        return NvFp4GemmConfig(
            32,
            64,
            32,
            2,
            2,
            left_in_registers=False,
            lds_mode="swizzle",
            lds_buffers=2 if k > 32 else 1,
        )
    down = (n, k) == (5120, 17408)
    gate = (n, k) == (17408, 5120)
    if (down or gate) and m == 8196:
        return NvFp4RowSplitConfig(8192, _tile(8192, down, gate), _tile(16, down, gate))
    return _tile(m, down, gate)


def _tile(m: int, down: bool, gate: bool) -> NvFp4GemmConfig:
    if m <= 16:
        return NvFp4GemmConfig(
            group_tile_n=16,
            waves_per_group_n=1,
            right_in_registers=True,
            workgroup_split_k=2 if down else 1,
            wave_groups_n=4 if gate and m > 1 else 1,
            traversal_group_m=8 if down and m > 1 else 1,
            right_cache_modifier=4 if down and m == 1 else 0,
            left_cache_modifier=4 if down and m == 1 else 0,
        )
    if m <= 32:
        return NvFp4GemmConfig(
            32,
            64,
            64,
            1,
            4,
            split_k=4 if down else 1,
            right_cache_modifier=2 if down else 0,
        )
    if down and m <= 48:
        return NvFp4GemmConfig(32, 64, 64, 1, 4, lds_mode="lanes")
    if m <= 64 or (down and m == 128):
        return NvFp4GemmConfig(
            64, 64, 64, 2, 2, lds_mode="lanes" if down or m == 64 else "padding"
        )
    if m <= 96:
        if gate:
            return NvFp4GemmConfig(
                96, 64, 64, 2, 2, 4, left_in_registers=False, lds_mode="swizzle"
            )
        return NvFp4GemmConfig(96, 64, 64, 2, 2)
    if gate and m > 512:
        traversal = 16 if m <= 1024 else 2 if m <= 2048 else 1
        return NvFp4GemmConfig(
            128, 128, 64, 2, 2, traversal, k_unroll=1, left_in_registers=False
        )
    if down or gate:
        return NvFp4GemmConfig(
            128,
            64,
            128,
            2,
            2,
            4,
            k_unroll=1,
            left_in_registers=False,
            lds_mode="swizzle",
        )
    return NvFp4GemmConfig(
        128, 64, 64, 2, 2, 4, k_unroll=1, left_in_registers=False, lds_mode="swizzle"
    )

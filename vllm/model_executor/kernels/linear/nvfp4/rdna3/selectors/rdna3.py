# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""RDNA 3 scheduling for aligned BF16 projections."""

from vllm.utils.math_utils import cdiv

from ..types import NvFp4DotConfig, NvFp4RowSplitConfig, NvFp4WmmaConfig, Schedule
from . import rdna35


def _dot(m: int, n: int, k: int, num_cu: int) -> Schedule:
    rows = min(8, 1 << (m - 1).bit_length())
    if n <= 16 * num_cu:
        rows = min(rows, 4)
        columns = 4 if m > 16 else 2
        waves = 8
        stage = 2048
    elif m == 1 and n >= 256 * num_cu:
        columns, waves, stage = 4, 8, 1024 if k < 4096 else 2048
    elif m == 1 and n >= 64 * num_cu and k <= 5120:
        columns, waves, stage = 16, 4, 256
    else:
        columns, waves, stage = 8, 8, 512
    return Schedule(
        NvFp4DotConfig(
            group_tile_m=rows,
            group_tile_n=columns,
            stage_k=stage,
            waves_per_group_n=waves,
            lanes_per_column=32 // columns,
            k_unroll=2 if m == 1 and stage <= 512 else 1,
            right_cache_modifier=6,
            scale_cache_modifier=2,
        )
    )


def _narrow_wmma(m: int, n: int, num_cu: int) -> Schedule:
    # Reduce within a workgroup when there are very few column tiles.
    narrow = n <= 8 * num_cu and m <= 128
    rows = 16 if narrow or m <= 48 else 32
    return Schedule(
        NvFp4WmmaConfig(
            group_tile_m=rows,
            group_tile_n=16,
            stage_k=128 if narrow else 64,
            waves_per_group_n=1,
            traversal_group_m=2,
            right_cache_modifier=6,
            workgroup_split_k=8,
            palette_in_lds=True,
            packed_stage_offset=not narrow,
        )
    )


def _small_wmma(m: int, n: int, k: int, num_cu: int) -> Schedule:
    # Keep wave tiles aligned to the 16-row WMMA fragment.
    deep = k >= 24576
    wide = n >= 128 * num_cu
    # Five row fragments cannot be divided evenly across two waves. Use
    # column waves and keep the K stage small for wider tiles.
    if deep and 64 < m <= 80 and n % 128 == 0 and k % 256 == 0:
        columns = 128 if wide else 64
        blocks = n // columns
        split = cdiv(2 * num_cu, blocks) if wide else min(6, cdiv(10 * num_cu, blocks))
        return Schedule(
            NvFp4WmmaConfig(
                group_tile_m=80,
                group_tile_n=columns,
                stage_k=32 if wide else 64,
                waves_per_group_n=columns // 16,
                split_k=split,
                right_cache_modifier=4 if wide else 6,
                left_in_registers=wide,
                palette_in_lds=True,
                packed_stage_offset=not wide,
            )
        )
    rows = cdiv(m, 16) * 16 if m <= 64 else 96
    if deep and not wide and rows == 48:
        rows = 64
    if deep and wide and rows == 96:
        # Reduce the accumulator footprint of six row fragments.
        columns = 32
    elif k <= 2048 and m <= 80:
        columns = 16
    elif (
        (n >= 256 * num_cu and 16 < m <= 48)
        or (k >= 16384 and rows >= 64)
        or (deep and wide)
    ):
        columns = 64
    else:
        columns = 32
    waves_m = 1 if rows <= 48 else 2
    waves_n = columns // 16 if rows <= 48 else max(1, columns // 32)
    if deep and not wide:
        if rows <= 64:
            waves_m = rows // 16
        waves_n = 1

    # Target more independent blocks for deep reductions. Cap the number of
    # partial outputs for tall tiles and leave two K stages per partition.
    if n <= 64 * num_cu and rows == 48:
        blocks_per_cu = 4
    elif deep and wide:
        blocks_per_cu = 5 if rows == 48 else 6
    elif n <= 64 * num_cu or k >= 12288:
        blocks_per_cu = 12
    elif k <= 4096:
        blocks_per_cu = 6
    else:
        blocks_per_cu = 8
    blocks = cdiv(n, columns)
    limit = 4 if deep or rows >= 96 else 12
    split = min(limit, k // 128, cdiv(blocks_per_cu * num_cu, blocks))
    local_split = 1
    if columns == 16 and m <= 64:
        local_split, split = 2, 1
    return Schedule(
        NvFp4WmmaConfig(
            group_tile_m=rows,
            group_tile_n=columns,
            waves_per_group_m=waves_m,
            waves_per_group_n=waves_n,
            split_k=split,
            workgroup_split_k=local_split,
            right_cache_modifier=6 if m <= 32 else 4,
            palette_in_lds=True,
            packed_stage_offset=True,
        )
    )


def _partial_prefill(m: int, n: int, k: int, num_cu: int) -> Schedule:
    # A separate tail avoids padding a nearly empty tile. Below 256 rows
    # only wide projections amortize the extra launch and weight reads.
    tail = m % 128
    split = m >= 256 and tail <= 32
    if 192 < m <= 208 and n >= 256 * num_cu and k <= 6656:
        tail = m - 192
        split = True

    # Use 64 rows when that avoids a half-empty 128-row tile.
    bulk = m - tail if split else m
    short = 0 < bulk % 128 <= 64
    tile = NvFp4WmmaConfig(
        group_tile_m=64 if short else 128,
        group_tile_n=32,
        waves_per_group_m=2 if short else 4,
        waves_per_group_n=1,
        traversal_group_m=1 if short else 4,
        k_unroll=2 if short else 4,
        palette_in_lds=not short,
        packed_stage_offset=not short,
    )
    if split:
        remainder = _small_wmma(tail, n, k, num_cu).config
        assert isinstance(remainder, NvFp4WmmaConfig)
        return Schedule(NvFp4RowSplitConfig(bulk, tile, remainder))
    return Schedule(tile)


def _prefill(m: int, n: int, k: int, num_cu: int) -> Schedule:
    if m >= 8192 and k <= 2048 and n <= 256 * num_cu:
        return Schedule(None)
    if (
        m >= 2048
        and m % 1024 == 0
        and 96 * num_cu <= n <= 384 * num_cu
        and 4096 <= k <= 6144
    ):
        return Schedule(None, 1024, True)
    if m >= 1024 and n >= 64 * num_cu and (m >= 4096 or n >= 256 * num_cu):
        return Schedule(
            NvFp4WmmaConfig(
                group_tile_m=256,
                group_tile_n=128,
                waves_per_group_m=4,
                traversal_group_m=4,
                k_unroll=1,
                left_in_registers=False,
            )
        )
    rows = 64 if m <= 128 and k <= 2048 else 128
    columns = 32 if m <= 512 and k <= 8192 and n < 512 * num_cu else 64
    blocks = cdiv(m, rows) * cdiv(n, columns)
    split = min(3, cdiv(8 * num_cu, blocks)) if k >= 8192 else 1
    return Schedule(
        NvFp4WmmaConfig(
            group_tile_m=rows,
            group_tile_n=columns,
            waves_per_group_m=4,
            waves_per_group_n=1,
            traversal_group_m=4,
            split_k=split,
            k_unroll=4 if columns == 32 and rows == 128 else 2,
            right_cache_modifier=6 if m <= 128 else 0,
            palette_in_lds=True,
            packed_stage_offset=m <= 512,
        )
    )


def select_schedule(
    m: int, n: int, k: int, num_cu: int, *, aligned: bool, bf16: bool
) -> Schedule:
    if aligned and bf16 and n % 32 == 0 and k >= 2048 and k % 128 == 0:
        if n <= 16 * num_cu:
            dot_limit = 40 if n <= 8 * num_cu else 4
        else:
            dot_limit = 6 if n > 64 * num_cu and k >= 4096 else 7
        if m <= dot_limit:
            return _dot(m, n, k, num_cu)
        if n <= 16 * num_cu:
            if m <= 128 or (m % 128 == 0 and (n <= 8 * num_cu or m < 1024)):
                return _narrow_wmma(m, n, num_cu)
            # Use more row tiles until the 32-row schedule fills the grid.
            if n <= 2 * num_cu and k == 5120 and m < 512:
                if m >= 384:
                    return _narrow_wmma(m, n, num_cu)
                # More than two blocks per CU favor the smaller reduction.
                tiles = cdiv(m, 16) * (n // 16)
                wide_split = tiles <= 2 * num_cu
                return Schedule(
                    NvFp4WmmaConfig(
                        group_tile_n=16,
                        waves_per_group_n=1,
                        workgroup_split_k=16 if wide_split else 8,
                        right_cache_modifier=6 if wide_split else 0,
                        palette_in_lds=True,
                    )
                )
            if m >= 4096 and m % 512 == 0:
                return Schedule(None, 512, True)
        elif n % 64 == 0:
            if m <= 96:
                return _small_wmma(m, n, k, num_cu)
            # Keep the fallback schedule for power-of-two deep K strides.
            if (
                160 < m < 512
                and m % 128
                and 80 * num_cu <= n <= 1024 * num_cu
                and n % 512 == 0
                and 4096 <= k <= 33280
                and k % 512 == 0
                and k % 16384 != 0
                and (n < 192 * num_cu or k <= 6656)
            ):
                return _partial_prefill(m, n, k, num_cu)
            if m <= 128 or (m % 128 == 0 and n % 128 == 0):
                return _prefill(m, n, k, num_cu)
    return rdna35.select_schedule(
        m, n, k, num_cu, aligned=aligned, bf16=bf16, rdna3_fallback=True
    )

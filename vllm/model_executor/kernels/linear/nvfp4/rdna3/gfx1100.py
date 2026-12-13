# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""RX 7900 XTX schedules for aligned BF16, keyed by (M, N, K)."""

from .config import NvFp4GemmConfig, Schedule

SCHEDULES = {
    (1, 96, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=1,
            group_tile_n=2,
            stage_k=1024,
            waves_per_group_n=4,
            k_unroll=4,
            right_cache_modifier=5,
            right_in_registers=True,
            b_lds_mode="baseline",
            lanes_per_column=16,
        )
    ),
    (1, 576, 7168): Schedule(
        NvFp4GemmConfig(
            group_tile_m=1,
            group_tile_n=2,
            stage_k=6144,
            waves_per_group_n=8,
            right_cache_modifier=4,
            right_in_registers=True,
            b_lds_mode="baseline",
            lanes_per_column=16,
        )
    ),
    (1, 2048, 8192): Schedule(
        NvFp4GemmConfig(
            group_tile_m=1,
            group_tile_n=8,
            stage_k=512,
            waves_per_group_n=8,
            right_cache_modifier=7,
            right_in_registers=True,
            b_lds_mode="baseline",
            lanes_per_column=4,
            scale_cache_modifier=1,
        )
    ),
    (1, 4096, 14336): Schedule(
        NvFp4GemmConfig(
            group_tile_m=1,
            group_tile_n=16,
            stage_k=256,
            waves_per_group_n=4,
            right_cache_modifier=4,
            right_in_registers=True,
            b_lds_mode="baseline",
            lanes_per_column=4,
        )
    ),
    (1, 5120, 2048): Schedule(
        NvFp4GemmConfig(
            group_tile_m=1,
            group_tile_n=8,
            stage_k=256,
            waves_per_group_n=4,
            right_cache_modifier=6,
            right_in_registers=True,
            b_lds_mode="baseline",
            lanes_per_column=4,
            scale_cache_modifier=2,
        )
    ),
    (1, 5120, 6144): Schedule(
        NvFp4GemmConfig(
            group_tile_m=1,
            group_tile_n=4,
            stage_k=2048,
            waves_per_group_n=4,
            k_unroll=1,
            right_cache_modifier=4,
            right_in_registers=True,
            b_lds_mode="baseline",
            lanes_per_column=8,
            scale_cache_modifier=0,
        )
    ),
    (1, 5120, 14336): Schedule(
        NvFp4GemmConfig(
            group_tile_m=1,
            group_tile_n=4,
            stage_k=2048,
            waves_per_group_n=4,
            k_unroll=1,
            right_cache_modifier=4,
            right_in_registers=True,
            b_lds_mode="baseline",
            lanes_per_column=8,
        )
    ),
    (1, 5120, 17408): Schedule(
        NvFp4GemmConfig(
            group_tile_m=1,
            group_tile_n=8,
            stage_k=512,
            waves_per_group_n=8,
            right_cache_modifier=2,
            right_in_registers=True,
            b_lds_mode="baseline",
            lanes_per_column=4,
        )
    ),
    (1, 5120, 32768): Schedule(
        NvFp4GemmConfig(
            group_tile_m=1,
            group_tile_n=8,
            stage_k=1024,
            waves_per_group_n=8,
            k_unroll=1,
            right_cache_modifier=2,
            right_in_registers=True,
            b_lds_mode="baseline",
            lanes_per_column=4,
        )
    ),
    (1, 6144, 4096): Schedule(
        NvFp4GemmConfig(
            group_tile_m=1,
            group_tile_n=32,
            stage_k=128,
            waves_per_group_n=8,
            right_cache_modifier=6,
            right_in_registers=True,
            b_lds_mode="baseline",
            lanes_per_column=4,
        )
    ),
    (1, 7168, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=1,
            group_tile_n=32,
            stage_k=128,
            waves_per_group_n=4,
            right_cache_modifier=6,
            right_in_registers=True,
            b_lds_mode="baseline",
            lanes_per_column=4,
        )
    ),
    (1, 8192, 3840): Schedule(
        NvFp4GemmConfig(
            group_tile_m=1,
            group_tile_n=16,
            stage_k=256,
            k_unroll=1,
            right_cache_modifier=6,
            left_cache_modifier=2,
            right_in_registers=True,
            b_lds_mode="baseline",
            lanes_per_column=4,
        )
    ),
    (1, 8192, 28672): Schedule(
        NvFp4GemmConfig(
            group_tile_m=1,
            group_tile_n=8,
            stage_k=512,
            waves_per_group_n=8,
            right_in_registers=True,
            b_lds_mode="baseline",
            lanes_per_column=4,
        )
    ),
    (1, 14336, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=1,
            group_tile_n=4,
            stage_k=1024,
            waves_per_group_n=8,
            right_cache_modifier=4,
            right_in_registers=True,
            b_lds_mode="baseline",
            lanes_per_column=8,
        )
    ),
    (1, 16384, 3072): Schedule(
        NvFp4GemmConfig(
            group_tile_m=1,
            group_tile_n=4,
            stage_k=1024,
            waves_per_group_n=8,
            k_unroll=3,
            right_cache_modifier=6,
            right_in_registers=True,
            b_lds_mode="baseline",
            lanes_per_column=8,
            scale_cache_modifier=2,
        )
    ),
    (1, 16384, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=1,
            group_tile_n=4,
            stage_k=2048,
            waves_per_group_n=8,
            k_unroll=1,
            right_cache_modifier=2,
            right_in_registers=True,
            b_lds_mode="baseline",
            lanes_per_column=8,
        )
    ),
    (1, 28672, 4096): Schedule(
        NvFp4GemmConfig(
            group_tile_m=1,
            group_tile_n=4,
            stage_k=2048,
            waves_per_group_n=8,
            k_unroll=1,
            right_cache_modifier=2,
            right_in_registers=True,
            b_lds_mode="baseline",
            lanes_per_column=8,
        )
    ),
    (1, 34816, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=1,
            group_tile_n=4,
            stage_k=2048,
            waves_per_group_n=8,
            k_unroll=1,
            right_cache_modifier=2,
            right_in_registers=True,
            b_lds_mode="baseline",
            lanes_per_column=8,
        )
    ),
    (1, 51200, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=1,
            group_tile_n=8,
            stage_k=512,
            waves_per_group_n=8,
            k_unroll=1,
            right_cache_modifier=2,
            right_in_registers=True,
            b_lds_mode="baseline",
            lanes_per_column=4,
        )
    ),
    (128, 96, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_n=16,
            waves_per_group_n=1,
            right_cache_modifier=7,
            workgroup_split_k=8,
            palette_in_lds=True,
        )
    ),
    (128, 576, 7168): Schedule(
        NvFp4GemmConfig(
            group_tile_m=32,
            group_tile_n=16,
            waves_per_group_n=1,
            right_cache_modifier=4,
            workgroup_split_k=8,
            palette_in_lds=True,
            paired_weight_loads=True,
        )
    ),
    (128, 2048, 8192): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            waves_per_group_m=4,
            waves_per_group_n=1,
            split_k=3,
            palette_in_lds=True,
            packed_stage_offset=True,
        )
    ),
    (128, 4096, 14336): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            waves_per_group_m=4,
            waves_per_group_n=1,
            split_k=3,
            right_cache_modifier=2,
            palette_in_lds=True,
        )
    ),
    (128, 5120, 2048): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            group_tile_n=32,
            waves_per_group_m=4,
            waves_per_group_n=1,
            traversal_group_m=4,
            k_unroll=3,
            right_cache_modifier=6,
            paired_weight_loads=True,
            packed_stage_offset=True,
        )
    ),
    (128, 5120, 6144): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            waves_per_group_m=4,
            waves_per_group_n=1,
            split_k=3,
            k_unroll=4,
            palette_in_lds=True,
        )
    ),
    (128, 5120, 14336): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            waves_per_group_m=4,
            waves_per_group_n=1,
            split_k=3,
            k_unroll=5,
            palette_in_lds=True,
        )
    ),
    (128, 5120, 17408): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128, waves_per_group_m=4, waves_per_group_n=1, split_k=4
        )
    ),
    (128, 5120, 32768): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128, waves_per_group_m=4, waves_per_group_n=1, split_k=3
        )
    ),
    (128, 6144, 4096): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            group_tile_n=32,
            waves_per_group_m=4,
            waves_per_group_n=1,
            traversal_group_m=4,
            k_unroll=3,
            right_cache_modifier=6,
            palette_in_lds=True,
            packed_stage_offset=True,
        )
    ),
    (128, 7168, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            waves_per_group_m=4,
            waves_per_group_n=1,
            split_k=3,
            palette_in_lds=True,
        )
    ),
    (128, 8192, 3840): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            right_cache_modifier=2,
            palette_in_lds=True,
            paired_weight_loads=True,
        )
    ),
    (128, 8192, 28672): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            stage_k=32,
            waves_per_group_m=4,
            waves_per_group_n=1,
            split_k=4,
        )
    ),
    (128, 14336, 5120): Schedule(
        NvFp4GemmConfig(group_tile_m=128, waves_per_group_m=4, waves_per_group_n=1)
    ),
    (128, 16384, 3072): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            group_tile_n=32,
            waves_per_group_m=4,
            waves_per_group_n=1,
            traversal_group_m=2,
            k_unroll=3,
            right_cache_modifier=4,
            packed_stage_offset=True,
        )
    ),
    (128, 16384, 5120): Schedule(
        NvFp4GemmConfig(group_tile_m=128, waves_per_group_m=4, waves_per_group_n=1)
    ),
    (128, 28672, 4096): Schedule(
        NvFp4GemmConfig(group_tile_m=128, waves_per_group_m=4, waves_per_group_n=1)
    ),
    (128, 34816, 5120): Schedule(
        NvFp4GemmConfig(group_tile_m=128, waves_per_group_m=4, waves_per_group_n=1)
    ),
    (128, 51200, 5120): Schedule(
        NvFp4GemmConfig(group_tile_m=128, waves_per_group_m=4, waves_per_group_n=1)
    ),
    (512, 96, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=32,
            group_tile_n=16,
            waves_per_group_n=1,
            traversal_group_m=2,
            right_cache_modifier=4,
            b_lds_mode="padding_swizzle",
            workgroup_split_k=8,
            palette_in_lds=True,
            paired_weight_loads=True,
        )
    ),
    (512, 576, 7168): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=48,
            waves_per_group_m=8,
            waves_per_group_n=1,
            traversal_group_m=2,
            split_k=4,
            palette_in_lds=True,
            paired_weight_loads=True,
        )
    ),
    (512, 2048, 8192): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            waves_per_group_m=4,
            waves_per_group_n=1,
            traversal_group_m=4,
            split_k=3,
            palette_in_lds=True,
        )
    ),
    (512, 4096, 14336): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            waves_per_group_m=4,
            waves_per_group_n=1,
            traversal_group_m=4,
            paired_weight_loads=True,
        )
    ),
    (512, 5120, 2048): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128, waves_per_group_m=4, traversal_group_m=2, k_unroll=3
        )
    ),
    (512, 5120, 6144): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            right_cache_modifier=2,
            b_lds_mode="padding_swizzle",
        )
    ),
    (512, 5120, 14336): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            right_cache_modifier=2,
            b_lds_mode="padding_swizzle",
        )
    ),
    (512, 5120, 17408): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            right_cache_modifier=2,
            b_lds_mode="padding_swizzle",
        )
    ),
    (512, 5120, 32768): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            split_k=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (512, 6144, 4096): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            waves_per_group_m=4,
            waves_per_group_n=1,
            traversal_group_m=4,
        )
    ),
    (512, 7168, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            group_tile_n=128,
            stage_k=32,
            waves_per_group_m=2,
            waves_per_group_n=4,
            k_unroll=1,
            right_cache_modifier=2,
            left_in_registers=False,
            b_lds_mode="padding_swizzle",
        )
    ),
    (512, 8192, 3840): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            waves_per_group_m=4,
            waves_per_group_n=1,
            traversal_group_m=4,
        )
    ),
    (512, 8192, 28672): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (512, 14336, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (512, 16384, 3072): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            waves_per_group_m=4,
            waves_per_group_n=1,
            traversal_group_m=4,
        )
    ),
    (512, 16384, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            group_tile_n=128,
            stage_k=32,
            waves_per_group_m=2,
            waves_per_group_n=4,
            k_unroll=1,
            right_cache_modifier=2,
            left_in_registers=False,
            b_lds_mode="padding_swizzle",
        )
    ),
    (512, 28672, 4096): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            waves_per_group_m=4,
            waves_per_group_n=1,
            traversal_group_m=4,
        )
    ),
    (512, 34816, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (512, 51200, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (2048, 96, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=32,
            group_tile_n=32,
            stage_k=32,
            waves_per_group_n=1,
            right_cache_modifier=4,
            workgroup_split_k=4,
            palette_in_lds=True,
            paired_weight_loads=True,
        )
    ),
    (2048, 576, 7168): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            waves_per_group_m=4,
            right_cache_modifier=4,
            palette_in_lds=True,
            paired_weight_loads=True,
        )
    ),
    (2048, 2048, 8192): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            waves_per_group_m=4,
            waves_per_group_n=1,
            right_cache_modifier=4,
            b_lds_mode="padding_swizzle",
            paired_weight_loads=True,
        )
    ),
    (2048, 4096, 14336): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            group_tile_n=128,
            stage_k=32,
            waves_per_group_m=2,
            waves_per_group_n=4,
            k_unroll=1,
            right_cache_modifier=2,
            left_in_registers=False,
            b_lds_mode="padding_swizzle",
        )
    ),
    (2048, 5120, 2048): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (2048, 5120, 6144): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (2048, 5120, 14336): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (2048, 5120, 17408): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (2048, 5120, 32768): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (2048, 6144, 4096): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            group_tile_n=256,
            stage_k=32,
            waves_per_group_m=2,
            waves_per_group_n=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
            paired_weight_loads=True,
        )
    ),
    (2048, 7168, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            group_tile_n=128,
            stage_k=32,
            waves_per_group_m=2,
            waves_per_group_n=4,
            k_unroll=1,
            right_cache_modifier=2,
            left_in_registers=False,
            b_lds_mode="padding_swizzle",
        )
    ),
    (2048, 8192, 3840): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (2048, 8192, 28672): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (2048, 14336, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (2048, 16384, 3072): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (2048, 16384, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (2048, 28672, 4096): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            group_tile_n=256,
            stage_k=32,
            waves_per_group_m=2,
            waves_per_group_n=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
            paired_weight_loads=True,
        )
    ),
    (2048, 34816, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (2048, 51200, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (8192, 96, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=32,
            group_tile_n=16,
            waves_per_group_n=1,
            right_cache_modifier=4,
            workgroup_split_k=8,
            palette_in_lds=True,
            paired_weight_loads=True,
        )
    ),
    (8192, 576, 7168): Schedule(None, chunk_rows=512, batched=True),
    (8192, 2048, 8192): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (8192, 4096, 14336): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (8192, 5120, 2048): Schedule(None, chunk_rows=0, batched=False),
    (8192, 5120, 6144): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (8192, 5120, 14336): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (8192, 5120, 17408): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (8192, 5120, 32768): Schedule(
        NvFp4GemmConfig(
            group_tile_m=128,
            group_tile_n=256,
            stage_k=32,
            waves_per_group_m=2,
            waves_per_group_n=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
            paired_weight_loads=True,
        )
    ),
    (8192, 6144, 4096): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (8192, 7168, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (8192, 8192, 3840): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (8192, 8192, 28672): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (8192, 14336, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (8192, 16384, 3072): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (8192, 16384, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (8192, 28672, 4096): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (8192, 34816, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
    (8192, 51200, 5120): Schedule(
        NvFp4GemmConfig(
            group_tile_m=256,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            k_unroll=1,
            left_in_registers=False,
        )
    ),
}

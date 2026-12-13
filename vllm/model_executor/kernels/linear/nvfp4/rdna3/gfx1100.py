# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""RX 7900 XTX schedules for aligned BF16 with 48 reported multiprocessors.

Tiles are (M, N, K) and WMMA wave counts are (M, N). Short batches use
one VDOT to WMMA switch per projection. Larger shapes are exact matches
because the fastest decoded GEMM depends on M and chunk divisibility.
"""

from functools import partial

from .config import NvFp4GemmConfig, Schedule


def _dot(
    tile: tuple[int, int, int],
    waves: int,
    lanes_per_column: int,
    *,
    k_unroll: int = 1,
    right_cache: int = 6,
    left_cache: int = 0,
    scale_cache: int | None = 2,
) -> Schedule:
    m, n, k = tile
    return Schedule(
        NvFp4GemmConfig(
            group_tile_m=m,
            group_tile_n=n,
            stage_k=k,
            waves_per_group_n=waves,
            lanes_per_column=lanes_per_column,
            k_unroll=k_unroll,
            right_cache_modifier=right_cache,
            left_cache_modifier=left_cache,
            scale_cache_modifier=scale_cache,
            right_in_registers=True,
            b_lds_mode="baseline",
        )
    )


def _wmma(
    tile: tuple[int, int, int],
    waves: tuple[int, int],
    *,
    group_m: int = 1,
    split_k: int = 1,
    workgroup_split_k: int = 1,
    k_unroll: int = 2,
    right_cache: int = 0,
    left_cache: int = 0,
    left_in_registers: bool = True,
    b_lds_mode: str = "padding",
    palette_in_lds: bool = True,
    paired_weight_loads: bool = False,
    packed_stage_offset: bool = False,
) -> Schedule:
    m, n, k = tile
    waves_m, waves_n = waves
    return Schedule(
        NvFp4GemmConfig(
            group_tile_m=m,
            group_tile_n=n,
            stage_k=k,
            waves_per_group_m=waves_m,
            waves_per_group_n=waves_n,
            traversal_group_m=group_m,
            split_k=split_k,
            workgroup_split_k=workgroup_split_k,
            k_unroll=k_unroll,
            right_cache_modifier=right_cache,
            left_cache_modifier=left_cache,
            left_in_registers=left_in_registers,
            b_lds_mode=b_lds_mode,
            palette_in_lds=palette_in_lds,
            paired_weight_loads=paired_weight_loads,
            packed_stage_offset=packed_stage_offset,
        )
    )


_offset_wmma = partial(_wmma, packed_stage_offset=True)
_packed_wmma = partial(_offset_wmma, paired_weight_loads=True)
_prefill_wmma = partial(
    _wmma, palette_in_lds=False, left_in_registers=False, group_m=4, k_unroll=1
)


_PREFILL_256 = _prefill_wmma((256, 128, 64), (4, 2))
_PREFILL_128 = _wmma(
    (128, 64, 64), (4, 1), group_m=4, palette_in_lds=False, paired_weight_loads=True
)
_PREFILL_128_PALETTE = _wmma((128, 64, 64), (4, 1), group_m=4, paired_weight_loads=True)
_PREFILL_128_GROUP8 = _wmma((128, 64, 64), (4, 1), group_m=8, paired_weight_loads=True)

# Short batches use inclusive upper bounds on M for each (N, K). A None
# entry keeps the shared selector. A Schedule with config=None decodes first.
_SMALL_BATCH: dict[tuple[int, int], tuple[tuple[int, Schedule | None], ...]] = {
    (96, 5120): (
        (2, _dot((2, 2, 2048), 8, 16, right_cache=2, scale_cache=None)),
        (16, _dot((4, 2, 2048), 8, 16, right_cache=2, scale_cache=None)),
        (40, _dot((4, 4, 2048), 8, 8, k_unroll=2, scale_cache=None)),
        (
            48,
            _wmma(
                (16, 16, 128),
                (1, 1),
                group_m=2,
                k_unroll=1,
                right_cache=4,
                workgroup_split_k=8,
            ),
        ),
        (
            64,
            _wmma((16, 16, 128), (1, 1), group_m=8, right_cache=7, workgroup_split_k=8),
        ),
        (
            127,
            _wmma((16, 16, 128), (1, 1), group_m=2, right_cache=6, workgroup_split_k=8),
        ),
    ),
    (576, 7168): (
        (2, _dot((2, 2, 6144), 8, 16, right_cache=4, scale_cache=None)),
        (4, _dot((4, 2, 6144), 8, 16, right_cache=4, scale_cache=None)),
        (16, _wmma((16, 16, 64), (1, 1), k_unroll=1, workgroup_split_k=8)),
        (
            45,
            _wmma(
                (16, 16, 64),
                (1, 1),
                workgroup_split_k=16,
                palette_in_lds=False,
                packed_stage_offset=True,
            ),
        ),
        (
            64,
            _wmma(
                (32, 16, 64),
                (1, 1),
                right_cache=4,
                workgroup_split_k=8,
                paired_weight_loads=True,
            ),
        ),
        (
            127,
            _wmma((32, 16, 64), (1, 1), group_m=2, right_cache=4, workgroup_split_k=8),
        ),
    ),
    (2048, 8192): (
        (2, _dot((2, 16, 512), 16, 4, k_unroll=2)),
        (3, _dot((4, 16, 512), 16, 4, k_unroll=2)),
        (4, _dot((4, 8, 512), 8, 4, right_cache=7, scale_cache=1)),
        (7, _dot((8, 8, 512), 8, 4, right_cache=7, scale_cache=1)),
        (16, _offset_wmma((16, 64, 64), (1, 4), split_k=11, k_unroll=3, right_cache=6)),
        (28, _offset_wmma((32, 32, 64), (1, 2), split_k=9, right_cache=6)),
        (32, _wmma((32, 32, 128), (2, 1), split_k=6, right_cache=7)),
        (
            48,
            _wmma(
                (48, 32, 64),
                (1, 2),
                split_k=3,
                k_unroll=4,
                right_cache=7,
                b_lds_mode="padding_swizzle",
            ),
        ),
        (64, _packed_wmma((64, 64, 64), (2, 2), split_k=4)),
        (96, _offset_wmma((96, 32, 64), (2, 1), split_k=4, right_cache=4)),
        (
            127,
            _offset_wmma((128, 32, 64), (4, 1), split_k=3, k_unroll=5, right_cache=6),
        ),
    ),
    (4096, 14336): (
        (2, _dot((2, 8, 512), 4, 4)),
        (4, _dot((4, 8, 512), 4, 4, right_cache=7, scale_cache=3)),
        (16, _packed_wmma((16, 32, 64), (1, 2), split_k=4, right_cache=7)),
        (32, _offset_wmma((32, 32, 64), (1, 1), workgroup_split_k=4)),
        (48, _offset_wmma((48, 32, 64), (1, 2), split_k=3, k_unroll=3)),
        (64, _offset_wmma((64, 32, 64), (2, 1), split_k=3, k_unroll=3, right_cache=6)),
        (
            80,
            _wmma(
                (80, 128, 32),
                (1, 8),
                split_k=4,
                right_cache=6,
                paired_weight_loads=True,
            ),
        ),
        (96, _wmma((96, 32, 64), (2, 1), split_k=3, k_unroll=3)),
        (127, _offset_wmma((128, 32, 64), (4, 1), split_k=3, k_unroll=4)),
    ),
    (5120, 2048): (
        (2, _dot((2, 8, 512), 4, 4)),
        (4, _dot((4, 16, 256), 8, 2)),
        (7, _dot((8, 16, 256), 8, 2)),
        (
            16,
            _offset_wmma(
                (16, 16, 64), (1, 1), right_cache=7, left_cache=6, workgroup_split_k=2
            ),
        ),
        (
            32,
            _offset_wmma(
                (32, 16, 64), (1, 1), right_cache=4, left_cache=4, workgroup_split_k=2
            ),
        ),
        (48, _offset_wmma((48, 16, 64), (1, 1), split_k=2)),
        (64, _offset_wmma((64, 16, 64), (2, 1), workgroup_split_k=2)),
        (80, _offset_wmma((96, 16, 64), (2, 1), workgroup_split_k=2)),
        (96, _offset_wmma((96, 32, 64), (2, 2), k_unroll=3, right_cache=7)),
        (127, _offset_wmma((64, 32, 64), (4, 1), group_m=4, right_cache=6)),
    ),
    (5120, 6144): (
        (2, _dot((2, 2, 4096), 8, 16, right_cache=4, scale_cache=0)),
        (3, _dot((4, 16, 1024), 16, 4, right_cache=4, scale_cache=0)),
        (
            16,
            _packed_wmma((16, 32, 64), (1, 2), split_k=3, right_cache=6, left_cache=2),
        ),
        (32, _offset_wmma((32, 64, 64), (2, 2), split_k=3, k_unroll=4, right_cache=6)),
        (48, _offset_wmma((48, 32, 64), (1, 2), split_k=4, right_cache=4)),
        (64, _packed_wmma((64, 32, 64), (2, 1), split_k=3, right_cache=4)),
        (96, _packed_wmma((96, 64, 64), (2, 2), split_k=4, right_cache=6)),
        (127, _offset_wmma((128, 32, 64), (8, 1), split_k=3)),
    ),
    (5120, 14336): (
        (2, _dot((2, 16, 256), 8, 4)),
        (3, None),
        (6, _dot((8, 16, 256), 8, 4)),
        (16, _packed_wmma((16, 32, 64), (1, 2), split_k=4, right_cache=7)),
        (32, _packed_wmma((32, 32, 64), (1, 2), split_k=4, right_cache=6)),
        (48, _offset_wmma((48, 32, 64), (1, 2), split_k=4, right_cache=4)),
        (64, _packed_wmma((64, 32, 64), (2, 1), split_k=4, right_cache=4)),
        (96, _packed_wmma((96, 32, 64), (2, 1), split_k=4, right_cache=6)),
        (127, _offset_wmma((128, 64, 64), (4, 1), split_k=3, right_cache=6)),
    ),
    (5120, 17408): (
        (2, _dot((2, 8, 256), 4, 4)),
        (3, None),
        (5, _dot((8, 8, 256), 4, 4)),
        (16, _offset_wmma((16, 32, 64), (1, 2), split_k=4, right_cache=6)),
        (32, _packed_wmma((32, 32, 64), (1, 2), split_k=4, right_cache=6)),
        (
            48,
            _wmma(
                (48, 32, 64),
                (1, 1),
                split_k=4,
                palette_in_lds=False,
                packed_stage_offset=True,
            ),
        ),
        (64, _offset_wmma((64, 64, 64), (2, 2), split_k=4)),
        (96, _packed_wmma((96, 64, 64), (2, 2), split_k=4, right_cache=4)),
        (127, _offset_wmma((128, 64, 64), (4, 1), split_k=3, right_cache=4)),
    ),
    (5120, 32768): (
        (2, _dot((2, 16, 256), 8, 4, right_cache=4, scale_cache=0)),
        (4, _dot((4, 16, 256), 8, 2)),
        (7, _dot((8, 16, 256), 8, 2)),
        (16, _packed_wmma((16, 32, 64), (1, 1), split_k=4, right_cache=4)),
        (32, _packed_wmma((32, 32, 64), (2, 1), split_k=4, right_cache=6)),
        (
            48,
            _wmma(
                (64, 64, 64),
                (4, 1),
                split_k=4,
                right_cache=4,
                palette_in_lds=False,
                packed_stage_offset=True,
            ),
        ),
        (
            64,
            _wmma(
                (64, 64, 64),
                (4, 1),
                split_k=4,
                k_unroll=1,
                palette_in_lds=False,
                packed_stage_offset=True,
            ),
        ),
        (
            80,
            _offset_wmma(
                (80, 64, 64), (1, 4), split_k=6, right_cache=6, left_in_registers=False
            ),
        ),
        (93, _offset_wmma((96, 64, 64), (2, 1), split_k=4)),
        (127, _offset_wmma((128, 64, 64), (4, 1), group_m=4, split_k=3, right_cache=4)),
    ),
    (6144, 4096): (
        (2, _dot((2, 64, 128), 16, 2, k_unroll=2)),
        (3, _dot((4, 16, 128), 4, 4, k_unroll=2)),
        (4, _dot((4, 8, 512), 8, 4, k_unroll=2)),
        (7, _dot((8, 8, 256), 4, 4)),
        (
            16,
            _packed_wmma(
                (16, 32, 64), (1, 1), k_unroll=1, right_cache=6, workgroup_split_k=4
            ),
        ),
        (32, _offset_wmma((32, 32, 64), (1, 2), split_k=2, right_cache=6)),
        (
            48,
            _offset_wmma((48, 16, 64), (1, 1), split_k=2, right_cache=6, left_cache=4),
        ),
        (64, _packed_wmma((64, 32, 64), (2, 1), split_k=2, right_cache=4)),
        (96, _offset_wmma((96, 64, 64), (2, 4))),
        (127, _wmma((128, 32, 64), (4, 1), group_m=4, k_unroll=6, right_cache=4)),
    ),
    (7168, 5120): (
        (2, _dot((2, 16, 256), 4, 4)),
        (3, _dot((4, 16, 256), 4, 4)),
        (4, _dot((4, 8, 512), 8, 4)),
        (6, _dot((8, 8, 512), 8, 4, right_cache=7, scale_cache=3)),
        (16, _packed_wmma((16, 32, 64), (1, 2), split_k=2, right_cache=6)),
        (32, _offset_wmma((32, 32, 64), (1, 2), split_k=3, k_unroll=4, right_cache=6)),
        (48, _offset_wmma((48, 32, 64), (1, 2), split_k=2)),
        (64, _offset_wmma((64, 32, 64), (4, 1), split_k=2)),
        (80, _offset_wmma((96, 32, 64), (2, 1), split_k=2)),
        (96, _packed_wmma((96, 32, 64), (2, 1), split_k=2, right_cache=4)),
        (127, _wmma((128, 32, 64), (4, 1), right_cache=7)),
    ),
    (8192, 3840): (
        (2, _dot((2, 32, 256), 8, 2)),
        (3, _dot((4, 32, 256), 8, 2)),
        (6, _dot((8, 8, 512), 8, 4)),
        (16, _packed_wmma((16, 64, 64), (1, 4), split_k=2, k_unroll=3, right_cache=6)),
        (32, _packed_wmma((32, 64, 64), (1, 2), split_k=3, right_cache=6)),
        (48, _offset_wmma((48, 32, 64), (1, 2), split_k=3, right_cache=6)),
        (64, _wmma((64, 32, 64), (2, 1), split_k=3, right_cache=6)),
        (96, _packed_wmma((96, 32, 64), (2, 1), right_cache=6)),
        (127, _offset_wmma((128, 32, 64), (4, 1), split_k=2, k_unroll=8)),
    ),
    (8192, 28672): (
        (2, _dot((2, 16, 512), 16, 4)),
        (3, _dot((4, 16, 512), 16, 4)),
        (6, _dot((8, 8, 512), 8, 4, right_cache=7, scale_cache=3)),
        (16, _wmma((16, 64, 64), (1, 4), split_k=3, k_unroll=3, right_cache=4)),
        (
            32,
            _wmma(
                (32, 128, 32),
                (1, 4),
                split_k=8,
                right_cache=4,
                paired_weight_loads=True,
            ),
        ),
        (48, _offset_wmma((48, 64, 64), (1, 4), split_k=2, right_cache=6)),
        (64, _wmma((64, 64, 64), (4, 1), split_k=4, palette_in_lds=False)),
        (
            80,
            _wmma(
                (80, 128, 32),
                (1, 8),
                split_k=2,
                right_cache=4,
                paired_weight_loads=True,
            ),
        ),
        (96, _offset_wmma((96, 32, 64), (2, 1), split_k=2, right_cache=4)),
        (127, _offset_wmma((128, 64, 64), (4, 1), split_k=4, k_unroll=3)),
    ),
    (14336, 5120): (
        (2, _dot((2, 8, 512), 8, 4, right_cache=7, scale_cache=3)),
        (4, _dot((4, 8, 512), 8, 4, right_cache=7, scale_cache=3)),
        (6, _dot((8, 8, 512), 8, 4, right_cache=7, scale_cache=3)),
        (16, _packed_wmma((16, 32, 64), (1, 2), right_cache=6)),
        (32, _offset_wmma((32, 64, 64), (1, 4), right_cache=4)),
        (48, _packed_wmma((48, 64, 64), (1, 4))),
        (64, _packed_wmma((64, 32, 64), (2, 1), right_cache=6)),
        (80, _packed_wmma((80, 32, 64), (1, 2))),
        (96, _packed_wmma((96, 32, 64), (2, 1))),
        (127, _wmma((128, 32, 64), (4, 1), k_unroll=4, right_cache=6)),
    ),
    (16384, 3072): (
        (2, _dot((2, 8, 1024), 8, 8)),
        (3, _dot((4, 16, 1024), 16, 4, right_cache=4, scale_cache=0)),
        (7, _dot((8, 8, 512), 8, 4, right_cache=7, scale_cache=3)),
        (
            12,
            _wmma(
                (16, 64, 64),
                (1, 2),
                split_k=3,
                k_unroll=1,
                right_cache=6,
                paired_weight_loads=True,
            ),
        ),
        (
            16,
            _wmma(
                (16, 128, 64),
                (1, 4),
                split_k=3,
                k_unroll=1,
                right_cache=4,
                paired_weight_loads=True,
            ),
        ),
        (32, _offset_wmma((32, 64, 64), (2, 2), split_k=3, k_unroll=3, right_cache=7)),
        (48, _packed_wmma((48, 32, 64), (1, 2), right_cache=6)),
        (
            64,
            _wmma(
                (64, 32, 64),
                (4, 1),
                right_cache=6,
                palette_in_lds=False,
                packed_stage_offset=True,
            ),
        ),
        (96, _packed_wmma((96, 32, 64), (2, 1))),
        (127, _wmma((128, 32, 64), (4, 1), group_m=2, k_unroll=4, right_cache=6)),
    ),
    (16384, 5120): (
        (2, _dot((2, 8, 512), 4, 4)),
        (3, _dot((4, 8, 512), 4, 4)),
        (6, _dot((8, 16, 256), 8, 4)),
        (16, _packed_wmma((16, 32, 64), (1, 2), right_cache=6)),
        (32, _wmma((32, 32, 64), (1, 2), k_unroll=3, right_cache=6)),
        (48, _packed_wmma((48, 64, 64), (1, 4), right_cache=4)),
        (64, _offset_wmma((64, 32, 64), (4, 1))),
        (96, _packed_wmma((96, 32, 64), (2, 1))),
        (127, _offset_wmma((128, 32, 64), (4, 1), k_unroll=4, right_cache=6)),
    ),
    (28672, 4096): (
        (2, _dot((2, 8, 512), 4, 4, right_cache=7, scale_cache=3)),
        (4, _dot((4, 8, 512), 4, 4, right_cache=7, scale_cache=3)),
        (6, _dot((8, 16, 256), 8, 2)),
        (
            16,
            _wmma(
                (16, 32, 64),
                (1, 2),
                right_cache=6,
                palette_in_lds=False,
                packed_stage_offset=True,
            ),
        ),
        (32, _wmma((32, 32, 64), (1, 1), right_cache=2, palette_in_lds=False)),
        (
            48,
            _wmma(
                (48, 32, 64),
                (1, 1),
                right_cache=4,
                palette_in_lds=False,
                packed_stage_offset=True,
            ),
        ),
        (64, _offset_wmma((64, 32, 64), (4, 1), right_cache=6)),
        (96, _packed_wmma((96, 32, 64), (2, 1), right_cache=6)),
        (
            127,
            _wmma(
                (128, 64, 64),
                (4, 1),
                group_m=4,
                right_cache=6,
                paired_weight_loads=True,
            ),
        ),
    ),
    (34816, 5120): (
        (2, _dot((2, 8, 512), 4, 4)),
        (3, _dot((4, 8, 512), 4, 4)),
        (6, _dot((8, 8, 256), 4, 4)),
        (16, _wmma((16, 64, 64), (1, 2), right_cache=7, palette_in_lds=False)),
        (32, _offset_wmma((32, 32, 64), (2, 2), k_unroll=4, right_cache=7)),
        (48, _packed_wmma((48, 64, 64), (1, 4))),
        (64, _wmma((64, 32, 64), (4, 1), k_unroll=4, palette_in_lds=False)),
        (80, _packed_wmma((80, 64, 64), (1, 4), right_cache=6)),
        (96, _packed_wmma((96, 32, 64), (2, 1))),
        (
            127,
            _offset_wmma((128, 32, 64), (4, 1), group_m=4, k_unroll=3, right_cache=6),
        ),
    ),
    (51200, 5120): (
        (2, _dot((2, 8, 256), 4, 4)),
        (4, _dot((4, 8, 256), 4, 4)),
        (6, _dot((8, 8, 256), 4, 4, right_cache=7, scale_cache=3)),
        (16, _packed_wmma((16, 64, 64), (1, 4))),
        (32, _offset_wmma((32, 64, 64), (1, 4), right_cache=6)),
        (48, _packed_wmma((48, 64, 64), (1, 4), right_cache=4)),
        (
            64,
            _wmma(
                (64, 64, 64),
                (2, 2),
                right_cache=7,
                palette_in_lds=False,
                paired_weight_loads=True,
            ),
        ),
        (80, _packed_wmma((80, 32, 64), (1, 2))),
        (96, _packed_wmma((96, 32, 64), (2, 1), right_cache=4)),
        (127, _packed_wmma((128, 64, 64), (4, 1))),
    ),
}

# Exact (M, N, K) entries for single tokens and prefill.
SCHEDULES = {
    (1, 96, 5120): _dot((1, 1, 1024), 2, 32, k_unroll=3, scale_cache=None),
    (1, 576, 7168): _dot(
        (1, 2, 6144), 8, 16, k_unroll=2, right_cache=4, scale_cache=None
    ),
    (1, 2048, 8192): _dot((1, 8, 512), 8, 4, k_unroll=2, right_cache=7, scale_cache=1),
    (1, 4096, 14336): _dot(
        (1, 16, 256), 4, 4, k_unroll=2, right_cache=4, scale_cache=None
    ),
    (1, 5120, 2048): _dot((1, 8, 256), 4, 4, k_unroll=2),
    (1, 5120, 6144): _dot(
        (1, 2, 2048), 8, 16, k_unroll=2, right_cache=4, scale_cache=0
    ),
    (1, 5120, 14336): _dot((1, 64, 128), 16, 1, k_unroll=2, scale_cache=None),
    (1, 5120, 17408): _dot((1, 8, 512), 8, 4, k_unroll=2, right_cache=4, scale_cache=0),
    (1, 5120, 32768): _dot((1, 8, 1024), 8, 4, right_cache=4, scale_cache=0),
    (1, 6144, 4096): _dot((1, 32, 128), 8, 4, k_unroll=2, scale_cache=None),
    (1, 7168, 5120): _dot((1, 32, 128), 4, 4, k_unroll=2, scale_cache=None),
    (1, 8192, 3840): _dot((1, 16, 256), 2, 4, left_cache=2, scale_cache=None),
    (1, 8192, 28672): _dot((1, 8, 512), 8, 4, k_unroll=2, right_cache=4, scale_cache=0),
    (1, 14336, 5120): _dot((1, 4, 1024), 8, 8, k_unroll=2, scale_cache=None),
    (1, 16384, 3072): _dot((1, 4, 1024), 8, 8, k_unroll=3),
    (1, 16384, 5120): _dot((1, 4, 2048), 8, 8),
    (1, 28672, 4096): _dot((1, 4, 2048), 8, 8, right_cache=7),
    (1, 34816, 5120): _dot((1, 4, 2048), 8, 8, right_cache=7),
    (1, 51200, 5120): _dot((1, 8, 512), 8, 4),
    (128, 96, 5120): _wmma(
        (16, 16, 128), (1, 1), group_m=2, right_cache=6, workgroup_split_k=8
    ),
    (128, 576, 7168): _wmma(
        (32, 16, 64), (1, 1), group_m=2, right_cache=4, workgroup_split_k=8
    ),
    (128, 2048, 8192): _offset_wmma(
        (128, 64, 64), (8, 1), split_k=3, k_unroll=4, right_cache=4
    ),
    (128, 4096, 14336): _offset_wmma(
        (128, 32, 64), (4, 1), split_k=3, k_unroll=4, right_cache=7, left_cache=4
    ),
    (128, 5120, 2048): _offset_wmma((64, 32, 64), (4, 1), group_m=4, right_cache=6),
    (128, 5120, 6144): _offset_wmma((128, 32, 64), (8, 1), split_k=3),
    (128, 5120, 14336): _offset_wmma((128, 64, 64), (4, 1), split_k=3, right_cache=6),
    (128, 5120, 17408): _offset_wmma((128, 64, 64), (4, 1), split_k=3, right_cache=6),
    (128, 5120, 32768): _offset_wmma(
        (128, 64, 64), (4, 1), group_m=4, split_k=3, right_cache=4
    ),
    (128, 6144, 4096): _wmma(
        (128, 32, 64), (4, 1), group_m=4, k_unroll=6, b_lds_mode="padding_swizzle"
    ),
    (128, 7168, 5120): _wmma((128, 32, 64), (4, 1), right_cache=7),
    (128, 8192, 3840): _offset_wmma((128, 32, 64), (4, 1), split_k=2, k_unroll=6),
    (128, 8192, 28672): _offset_wmma((128, 64, 64), (4, 1), split_k=4, k_unroll=3),
    (128, 14336, 5120): _wmma((128, 32, 64), (4, 1), k_unroll=4, right_cache=6),
    (128, 16384, 3072): _wmma(
        (128, 32, 64), (4, 1), group_m=2, k_unroll=3, right_cache=4
    ),
    (128, 16384, 5120): _offset_wmma(
        (128, 32, 64), (4, 1), group_m=4, k_unroll=5, right_cache=6
    ),
    (128, 28672, 4096): _wmma(
        (128, 64, 64), (4, 1), group_m=4, right_cache=6, paired_weight_loads=True
    ),
    (128, 34816, 5120): _offset_wmma(
        (128, 32, 64), (4, 1), group_m=4, k_unroll=3, right_cache=6
    ),
    (128, 51200, 5120): _packed_wmma((128, 64, 64), (4, 1)),
    (256, 96, 5120): _wmma(
        (16, 16, 64), (1, 1), group_m=2, right_cache=6, workgroup_split_k=8
    ),
    (256, 576, 7168): _wmma(
        (32, 16, 64), (1, 1), group_m=2, right_cache=4, workgroup_split_k=8
    ),
    (256, 2048, 8192): _offset_wmma((128, 32, 64), (4, 1), split_k=3, k_unroll=5),
    (256, 4096, 14336): _wmma(
        (128, 64, 64),
        (4, 1),
        split_k=3,
        right_cache=6,
        palette_in_lds=False,
        packed_stage_offset=True,
    ),
    (256, 5120, 2048): _wmma(
        (128, 32, 64), (4, 1), group_m=4, k_unroll=6, right_cache=6
    ),
    (256, 5120, 6144): _offset_wmma((128, 32, 64), (4, 1), k_unroll=8),
    (256, 5120, 14336): _wmma(
        (128, 64, 64), (4, 1), split_k=3, palette_in_lds=False, packed_stage_offset=True
    ),
    (256, 5120, 17408): _offset_wmma(
        (128, 64, 64), (4, 1), group_m=4, split_k=3, k_unroll=4, right_cache=4
    ),
    (256, 5120, 32768): _offset_wmma((128, 64, 64), (4, 1), split_k=3, right_cache=6),
    (256, 6144, 4096): _offset_wmma(
        (128, 32, 64), (4, 1), group_m=4, k_unroll=3, right_cache=6
    ),
    (256, 7168, 5120): _wmma((128, 32, 64), (4, 1), group_m=16),
    (256, 8192, 3840): _wmma((128, 32, 64), (4, 1), group_m=4, k_unroll=3),
    (256, 8192, 28672): _wmma(
        (128, 32, 64),
        (4, 1),
        split_k=2,
        k_unroll=4,
        right_cache=4,
        palette_in_lds=False,
        packed_stage_offset=True,
    ),
    (256, 14336, 5120): _offset_wmma((128, 32, 64), (4, 1), right_cache=4),
    (256, 16384, 3072): _offset_wmma(
        (128, 32, 64), (4, 1), group_m=2, k_unroll=3, right_cache=6
    ),
    (256, 16384, 5120): _offset_wmma((128, 32, 64), (4, 1), k_unroll=4),
    (256, 28672, 4096): _wmma(
        (128, 64, 64), (4, 1), right_cache=4, paired_weight_loads=True
    ),
    (256, 34816, 5120): _wmma(
        (128, 64, 64), (4, 1), group_m=4, right_cache=6, paired_weight_loads=True
    ),
    (256, 51200, 5120): _wmma((128, 64, 64), (4, 1), palette_in_lds=False),
    (384, 96, 5120): _wmma(
        (32, 16, 64), (1, 1), group_m=2, right_cache=4, workgroup_split_k=8
    ),
    (384, 576, 7168): _wmma(
        (32, 16, 64), (1, 1), group_m=2, right_cache=4, workgroup_split_k=8
    ),
    (384, 2048, 8192): _offset_wmma(
        (128, 64, 64), (8, 1), split_k=3, k_unroll=4, right_cache=4
    ),
    (384, 4096, 14336): _PREFILL_128,
    (384, 5120, 2048): _wmma(
        (128, 32, 64), (4, 1), group_m=4, k_unroll=6, right_cache=6
    ),
    (384, 5120, 6144): _offset_wmma((128, 32, 64), (4, 1), k_unroll=8),
    (384, 5120, 14336): _PREFILL_128,
    (384, 5120, 17408): _PREFILL_128_PALETTE,
    (384, 5120, 32768): _offset_wmma(
        (128, 64, 64), (4, 1), group_m=4, split_k=3, right_cache=4
    ),
    (384, 6144, 4096): _PREFILL_128_PALETTE,
    (384, 7168, 5120): _PREFILL_128,
    (384, 8192, 3840): _wmma((128, 64, 64), (4, 1), group_m=4, k_unroll=3),
    (384, 8192, 28672): _PREFILL_128,
    (384, 14336, 5120): _PREFILL_128,
    (384, 16384, 3072): _PREFILL_128,
    (384, 16384, 5120): _PREFILL_128,
    (384, 28672, 4096): _PREFILL_128,
    (384, 34816, 5120): _PREFILL_128,
    (384, 51200, 5120): _PREFILL_128,
    (512, 96, 5120): _wmma(
        (32, 16, 64), (1, 1), group_m=2, right_cache=4, workgroup_split_k=8
    ),
    (512, 576, 7168): _wmma(
        (256, 48, 64), (8, 1), group_m=2, split_k=4, paired_weight_loads=True
    ),
    (512, 2048, 8192): _offset_wmma((128, 32, 64), (4, 1), split_k=3, k_unroll=4),
    (512, 4096, 14336): _wmma(
        (128, 64, 64),
        (4, 1),
        split_k=3,
        right_cache=6,
        palette_in_lds=False,
        packed_stage_offset=True,
    ),
    (512, 5120, 2048): _wmma(
        (128, 32, 64), (4, 1), group_m=4, k_unroll=6, right_cache=4
    ),
    (512, 5120, 6144): _wmma(
        (128, 64, 64),
        (4, 1),
        group_m=4,
        right_cache=3,
        palette_in_lds=False,
        paired_weight_loads=True,
    ),
    (512, 5120, 14336): _offset_wmma(
        (128, 64, 64), (4, 1), split_k=3, k_unroll=6, right_cache=6
    ),
    (512, 5120, 17408): _offset_wmma(
        (128, 64, 64), (4, 1), group_m=4, split_k=3, k_unroll=4
    ),
    (512, 5120, 32768): _prefill_wmma(
        (256, 128, 64), (4, 2), split_k=3, b_lds_mode="padding_swizzle"
    ),
    (512, 6144, 4096): _wmma(
        (256, 128, 64),
        (4, 2),
        group_m=4,
        k_unroll=3,
        left_in_registers=False,
        palette_in_lds=False,
    ),
    (512, 7168, 5120): _offset_wmma((128, 32, 64), (4, 1), k_unroll=6, right_cache=4),
    (512, 8192, 3840): _wmma((128, 64, 64), (4, 1), group_m=4, k_unroll=3),
    (512, 8192, 28672): _PREFILL_128,
    (512, 14336, 5120): _PREFILL_128,
    (512, 16384, 3072): _wmma((128, 32, 64), (4, 1), k_unroll=5),
    (512, 16384, 5120): _wmma(
        (128, 32, 64),
        (4, 1),
        k_unroll=4,
        palette_in_lds=False,
        packed_stage_offset=True,
    ),
    (512, 28672, 4096): _wmma((128, 64, 64), (4, 1), group_m=4, palette_in_lds=False),
    (512, 34816, 5120): _PREFILL_128_PALETTE,
    (512, 51200, 5120): _PREFILL_128_GROUP8,
    (640, 96, 5120): _wmma(
        (32, 16, 64), (1, 1), group_m=2, right_cache=4, workgroup_split_k=8
    ),
    (640, 576, 7168): _packed_wmma((64, 32, 64), (2, 1), split_k=2),
    (640, 2048, 8192): _offset_wmma((128, 32, 64), (4, 1), split_k=3, k_unroll=4),
    (640, 4096, 14336): _wmma(
        (128, 64, 64),
        (4, 1),
        split_k=3,
        right_cache=6,
        palette_in_lds=False,
        packed_stage_offset=True,
    ),
    (640, 5120, 2048): _wmma(
        (128, 32, 64), (4, 1), group_m=4, k_unroll=6, right_cache=6
    ),
    (640, 5120, 6144): _offset_wmma((128, 32, 64), (4, 1), k_unroll=8),
    (640, 5120, 14336): _offset_wmma(
        (128, 64, 64), (4, 1), split_k=3, k_unroll=6, right_cache=6
    ),
    (640, 5120, 17408): _offset_wmma(
        (128, 64, 64), (4, 1), group_m=4, split_k=3, k_unroll=4, right_cache=4
    ),
    (640, 5120, 32768): _offset_wmma((128, 64, 64), (4, 1), split_k=3, right_cache=6),
    (640, 6144, 4096): _PREFILL_128_PALETTE,
    (640, 7168, 5120): _PREFILL_128,
    (640, 8192, 3840): _wmma((128, 32, 64), (4, 1), group_m=4, k_unroll=3),
    (640, 8192, 28672): _wmma(
        (128, 32, 64),
        (4, 1),
        split_k=2,
        k_unroll=4,
        right_cache=4,
        palette_in_lds=False,
        packed_stage_offset=True,
    ),
    (640, 14336, 5120): _offset_wmma((128, 32, 64), (4, 1), right_cache=4),
    (640, 16384, 3072): _PREFILL_128,
    (640, 16384, 5120): _PREFILL_128,
    (640, 28672, 4096): _PREFILL_128_PALETTE,
    (640, 34816, 5120): _PREFILL_128_PALETTE,
    (640, 51200, 5120): _PREFILL_128,
    (768, 96, 5120): _wmma(
        (32, 16, 64),
        (1, 1),
        group_m=2,
        right_cache=4,
        workgroup_split_k=8,
        paired_weight_loads=True,
    ),
    (768, 576, 7168): _packed_wmma((64, 32, 64), (2, 1), split_k=2),
    (768, 2048, 8192): _offset_wmma((128, 64, 64), (4, 1), split_k=3),
    (768, 5120, 2048): _wmma((128, 64, 64), (4, 2), k_unroll=3, palette_in_lds=False),
    (768, 5120, 6144): _PREFILL_128,
    (768, 5120, 14336): _PREFILL_128,
    (768, 5120, 17408): _PREFILL_128,
    (768, 5120, 32768): _PREFILL_128_PALETTE,
    (768, 6144, 4096): _PREFILL_128_PALETTE,
    (768, 7168, 5120): _PREFILL_128_PALETTE,
    (768, 8192, 3840): _PREFILL_128_PALETTE,
    (768, 14336, 5120): _PREFILL_128,
    (768, 16384, 3072): _wmma((128, 64, 64), (4, 1), group_m=4, palette_in_lds=False),
    (768, 16384, 5120): _PREFILL_128,
    (768, 28672, 4096): _wmma((128, 64, 64), (4, 1), group_m=4, palette_in_lds=False),
    (768, 34816, 5120): _PREFILL_128_PALETTE,
    (768, 51200, 5120): _PREFILL_128_GROUP8,
    (896, 96, 5120): _wmma(
        (32, 16, 64),
        (1, 1),
        group_m=2,
        right_cache=4,
        workgroup_split_k=8,
        paired_weight_loads=True,
    ),
    (896, 576, 7168): _offset_wmma((128, 32, 64), (4, 1)),
    (896, 2048, 8192): _offset_wmma((128, 32, 64), (4, 1), split_k=3, k_unroll=4),
    (896, 4096, 14336): _wmma(
        (128, 64, 64),
        (4, 1),
        split_k=3,
        right_cache=6,
        palette_in_lds=False,
        packed_stage_offset=True,
    ),
    (896, 5120, 2048): _wmma(
        (128, 32, 64), (4, 1), group_m=4, k_unroll=6, right_cache=4
    ),
    (896, 5120, 6144): _PREFILL_128,
    (896, 5120, 14336): _PREFILL_128,
    (896, 5120, 17408): _PREFILL_128,
    (896, 5120, 32768): _PREFILL_128_GROUP8,
    (896, 6144, 4096): _PREFILL_128_PALETTE,
    (896, 7168, 5120): _offset_wmma((128, 32, 64), (4, 1), k_unroll=6, right_cache=4),
    (896, 8192, 3840): _wmma((128, 64, 64), (4, 1), group_m=4, k_unroll=3),
    (896, 8192, 28672): _PREFILL_128,
    (896, 14336, 5120): _PREFILL_128,
    (896, 16384, 3072): _wmma((128, 32, 64), (4, 1), k_unroll=5),
    (896, 16384, 5120): _wmma(
        (128, 32, 64),
        (4, 1),
        k_unroll=4,
        palette_in_lds=False,
        packed_stage_offset=True,
    ),
    (896, 28672, 4096): _PREFILL_128,
    (896, 34816, 5120): _PREFILL_128,
    (896, 51200, 5120): _PREFILL_128,
    (1024, 96, 5120): _wmma(
        (32, 16, 64),
        (1, 1),
        group_m=2,
        right_cache=4,
        workgroup_split_k=8,
        paired_weight_loads=True,
    ),
    (1024, 576, 7168): _offset_wmma((128, 32, 64), (4, 1)),
    (1024, 2048, 8192): _offset_wmma((128, 64, 64), (4, 1), split_k=3),
    (1024, 4096, 14336): _PREFILL_128,
    (1024, 5120, 2048): _wmma(
        (128, 32, 64),
        (4, 1),
        group_m=4,
        k_unroll=3,
        right_cache=6,
        palette_in_lds=False,
        paired_weight_loads=True,
        packed_stage_offset=True,
    ),
    (1024, 5120, 6144): _PREFILL_128,
    (1024, 5120, 14336): _PREFILL_128_PALETTE,
    (1024, 5120, 17408): _PREFILL_128_GROUP8,
    (1024, 5120, 32768): _PREFILL_128_GROUP8,
    (1024, 7168, 5120): _PREFILL_128_GROUP8,
    (1024, 8192, 3840): _PREFILL_128_PALETTE,
    (1024, 8192, 28672): _PREFILL_128_GROUP8,
    (1024, 14336, 5120): _PREFILL_128_PALETTE,
    (1024, 16384, 3072): _PREFILL_128_GROUP8,
    (1024, 16384, 5120): _PREFILL_128_PALETTE,
    (1024, 28672, 4096): _PREFILL_128_PALETTE,
    (1280, 96, 5120): _wmma(
        (32, 16, 64), (1, 1), group_m=2, right_cache=4, workgroup_split_k=8
    ),
    (1280, 576, 7168): _wmma((128, 64, 64), (4, 2), right_cache=4),
    (1280, 2048, 8192): _PREFILL_128_PALETTE,
    (1280, 4096, 14336): _PREFILL_128,
    (1280, 5120, 2048): _PREFILL_128_PALETTE,
    (1280, 5120, 6144): _PREFILL_128,
    (1280, 5120, 14336): _PREFILL_128_PALETTE,
    (1280, 5120, 17408): _PREFILL_128,
    (1280, 5120, 32768): _PREFILL_128_PALETTE,
    (1280, 6144, 4096): _PREFILL_128_PALETTE,
    (1280, 7168, 5120): _PREFILL_128,
    (1280, 8192, 3840): _PREFILL_128,
    (1280, 8192, 28672): _PREFILL_128,
    (1280, 14336, 5120): _PREFILL_128,
    (1280, 16384, 3072): _wmma((128, 64, 64), (4, 1), group_m=4, palette_in_lds=False),
    (1280, 16384, 5120): _PREFILL_128,
    (1280, 28672, 4096): _PREFILL_128,
    (1280, 34816, 5120): _PREFILL_128,
    (1280, 51200, 5120): _PREFILL_128,
    (1536, 96, 5120): _wmma((32, 32, 32), (1, 1), right_cache=4, workgroup_split_k=4),
    (1536, 576, 7168): _packed_wmma((64, 32, 64), (2, 1), split_k=2),
    (1536, 5120, 2048): _PREFILL_128_PALETTE,
    (1792, 96, 5120): _wmma(
        (32, 16, 64), (1, 1), group_m=2, right_cache=4, workgroup_split_k=8
    ),
    (1792, 2048, 8192): _offset_wmma((128, 64, 64), (4, 1), split_k=3),
    (1792, 4096, 14336): _PREFILL_128,
    (1792, 5120, 2048): _PREFILL_128_PALETTE,
    (1792, 5120, 6144): _PREFILL_128,
    (1792, 7168, 5120): Schedule(None, chunk_rows=896, batched=True),
    (1792, 8192, 3840): _PREFILL_128_PALETTE,
    (1792, 8192, 28672): _PREFILL_128_GROUP8,
    (1792, 14336, 5120): _PREFILL_128_PALETTE,
    (1792, 16384, 3072): _PREFILL_128_PALETTE,
    (1792, 16384, 5120): _PREFILL_128_PALETTE,
    (2048, 96, 5120): _wmma(
        (32, 32, 32),
        (1, 1),
        right_cache=4,
        workgroup_split_k=4,
        paired_weight_loads=True,
    ),
    (2048, 576, 7168): _wmma((128, 64, 64), (4, 2), right_cache=4),
    (2048, 2048, 8192): _PREFILL_128_PALETTE,
    (2048, 4096, 14336): _PREFILL_128,
    (2048, 5120, 2048): _PREFILL_128_PALETTE,
    (2048, 5120, 6144): Schedule(None, chunk_rows=512, batched=True),
    (2048, 5120, 14336): Schedule(None, chunk_rows=1024, batched=True),
    (2048, 5120, 17408): _PREFILL_128_GROUP8,
    (2048, 5120, 32768): _PREFILL_256,
    (2048, 6144, 4096): _prefill_wmma((128, 256, 32), (2, 4), paired_weight_loads=True),
    (2048, 7168, 5120): Schedule(None, chunk_rows=1024, batched=True),
    (2048, 8192, 3840): _PREFILL_128_PALETTE,
    (2048, 8192, 28672): _PREFILL_256,
    (2048, 14336, 5120): _PREFILL_128_PALETTE,
    (2048, 16384, 3072): _PREFILL_128_PALETTE,
    (2048, 16384, 5120): _PREFILL_128_PALETTE,
    (2048, 28672, 4096): _prefill_wmma(
        (128, 256, 32), (2, 4), paired_weight_loads=True
    ),
    (2048, 34816, 5120): _PREFILL_256,
    (2048, 51200, 5120): _PREFILL_256,
    (2560, 96, 5120): _wmma(
        (32, 16, 64), (1, 1), group_m=2, right_cache=4, workgroup_split_k=8
    ),
    (2560, 2048, 8192): _PREFILL_128_PALETTE,
    (2560, 4096, 14336): _PREFILL_128,
    (2560, 5120, 2048): _PREFILL_128_PALETTE,
    (2560, 5120, 6144): Schedule(None, chunk_rows=1280, batched=True),
    (2560, 5120, 14336): Schedule(None, chunk_rows=512, batched=True),
    (2560, 5120, 17408): _PREFILL_128_GROUP8,
    (2560, 7168, 5120): Schedule(None, chunk_rows=1280, batched=True),
    (2560, 8192, 3840): Schedule(None, chunk_rows=1280, batched=True),
    (2560, 14336, 5120): _PREFILL_128_PALETTE,
    (3072, 96, 5120): _wmma(
        (32, 16, 64),
        (1, 1),
        right_cache=4,
        workgroup_split_k=8,
        paired_weight_loads=True,
    ),
    (3072, 576, 7168): Schedule(None, chunk_rows=384, batched=True),
    (3584, 96, 5120): _wmma(
        (32, 16, 64), (1, 1), group_m=2, right_cache=4, workgroup_split_k=8
    ),
    (3584, 576, 7168): _wmma(
        (256, 48, 64), (8, 1), group_m=2, split_k=4, paired_weight_loads=True
    ),
    (3584, 2048, 8192): _PREFILL_128_PALETTE,
    (3584, 4096, 14336): _PREFILL_128,
    (3584, 5120, 2048): _PREFILL_128_PALETTE,
    (3584, 5120, 6144): Schedule(None, chunk_rows=512, batched=True),
    (3584, 7168, 5120): Schedule(None, chunk_rows=512, batched=True),
    (4096, 96, 5120): _offset_wmma(
        (32, 16, 64), (1, 1), right_cache=4, workgroup_split_k=8
    ),
    (4096, 2048, 8192): _PREFILL_128_PALETTE,
    (4096, 5120, 2048): _PREFILL_128_PALETTE,
    (4096, 5120, 6144): Schedule(None, chunk_rows=512, batched=True),
    (4096, 5120, 14336): Schedule(None),
    (4096, 8192, 3840): Schedule(None, chunk_rows=1024, batched=True),
    (4608, 96, 5120): _offset_wmma(
        (32, 16, 64), (1, 1), right_cache=4, workgroup_split_k=8
    ),
    (4608, 576, 7168): _wmma((128, 64, 64), (4, 2), right_cache=4),
    (4608, 4096, 14336): Schedule(None),
    (5120, 96, 5120): _offset_wmma(
        (32, 16, 64), (1, 1), right_cache=4, workgroup_split_k=8
    ),
    (5120, 576, 7168): _wmma(
        (128, 64, 64), (4, 2), right_cache=4, paired_weight_loads=True
    ),
    (5120, 2048, 8192): _PREFILL_128_PALETTE,
    (5120, 4096, 14336): Schedule(None),
    (5120, 7168, 5120): Schedule(None, chunk_rows=1024, batched=True),
    (5632, 96, 5120): _offset_wmma(
        (32, 16, 64), (1, 1), right_cache=4, workgroup_split_k=8
    ),
    (5632, 2048, 8192): _PREFILL_128_PALETTE,
    (5632, 5120, 2048): _PREFILL_128_PALETTE,
    (5632, 5120, 6144): Schedule(None, chunk_rows=512, batched=True),
    (5632, 7168, 5120): Schedule(None, chunk_rows=2816, batched=True),
    (5632, 8192, 3840): Schedule(None, chunk_rows=2816, batched=True),
    (6144, 96, 5120): _offset_wmma(
        (32, 16, 64), (1, 1), right_cache=4, workgroup_split_k=8
    ),
    (6144, 576, 7168): Schedule(None, chunk_rows=384, batched=True),
    (6144, 6144, 4096): Schedule(None, chunk_rows=1024, batched=True),
    (6144, 7168, 5120): Schedule(None, chunk_rows=1024, batched=True),
    (6144, 28672, 4096): Schedule(None),
    (6656, 96, 5120): _offset_wmma(
        (32, 16, 64), (1, 1), right_cache=4, workgroup_split_k=8
    ),
    (6656, 2048, 8192): _PREFILL_128_PALETTE,
    (6656, 7168, 5120): Schedule(None, chunk_rows=512, batched=True),
    (7168, 96, 5120): _offset_wmma(
        (32, 16, 64), (1, 1), right_cache=4, workgroup_split_k=8
    ),
    (7168, 2048, 8192): Schedule(None, chunk_rows=1024, batched=True),
    (7168, 5120, 6144): Schedule(None, chunk_rows=512, batched=True),
    (7168, 6144, 4096): Schedule(None),
    (7168, 7168, 5120): Schedule(None, chunk_rows=1024, batched=True),
    (7168, 28672, 4096): Schedule(None, chunk_rows=1024, batched=True),
    (7168, 51200, 5120): Schedule(None, chunk_rows=4096, batched=False),
    (7680, 96, 5120): _offset_wmma(
        (32, 16, 64), (1, 1), right_cache=4, workgroup_split_k=8
    ),
    (7680, 576, 7168): Schedule(None, chunk_rows=512, batched=True),
    (7680, 6144, 4096): Schedule(None),
    (7680, 28672, 4096): Schedule(None),
    (7680, 34816, 5120): Schedule(None, chunk_rows=3840, batched=True),
    (7680, 51200, 5120): Schedule(None, chunk_rows=3840, batched=True),
    (8192, 96, 5120): _offset_wmma(
        (32, 16, 64), (1, 1), right_cache=4, workgroup_split_k=8
    ),
    (8192, 576, 7168): Schedule(None, chunk_rows=512, batched=True),
    (8192, 2048, 8192): _PREFILL_256,
    (8192, 4096, 14336): _PREFILL_256,
    (8192, 5120, 2048): Schedule(None),
    (8192, 5120, 6144): Schedule(None, chunk_rows=512, batched=True),
    (8192, 5120, 14336): _PREFILL_256,
    (8192, 5120, 17408): _PREFILL_256,
    (8192, 5120, 32768): _prefill_wmma(
        (128, 256, 32), (2, 4), paired_weight_loads=True
    ),
    (8192, 6144, 4096): Schedule(None, chunk_rows=1024, batched=True),
    (8192, 7168, 5120): Schedule(None, chunk_rows=4096, batched=True),
    (8192, 8192, 3840): _PREFILL_256,
    (8192, 8192, 28672): _PREFILL_256,
    (8192, 14336, 5120): _PREFILL_256,
    (8192, 16384, 3072): _PREFILL_256,
    (8192, 16384, 5120): _PREFILL_256,
    (8192, 28672, 4096): Schedule(None, chunk_rows=4096, batched=True),
    (8192, 34816, 5120): Schedule(None, chunk_rows=1024, batched=True),
    (8192, 51200, 5120): Schedule(None, chunk_rows=4096, batched=False),
}


def select_gfx1100(m: int, n: int, k: int) -> Schedule | None:
    if 2 <= m <= 127:
        for limit, schedule in _SMALL_BATCH.get((n, k), ()):
            if m <= limit:
                return schedule
        return None
    return SCHEDULES.get((m, n, k))

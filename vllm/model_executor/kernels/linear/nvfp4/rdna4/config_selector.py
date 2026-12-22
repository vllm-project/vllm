# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Select the activation and projection schedules for RDNA 4."""

from dataclasses import replace
from functools import lru_cache

from .types import (
    NvFp4DotConfig,
    NvFp4GemmConfig,
    NvFp4RowSplitConfig,
    NvFp4ShortWmmaConfig,
    NvFp4WmmaSchedule,
)


@lru_cache(maxsize=512)
def select_schedule(
    m: int, n: int, k: int, *, bf16_conversion: bool
) -> NvFp4DotConfig | NvFp4ShortWmmaConfig | NvFp4WmmaSchedule:
    activation = _select_activation(m, n, k) if bf16_conversion else None
    if activation is None:
        return NvFp4WmmaSchedule(_select_wmma(m, n, k, bf16_conversion=False), 0, ())

    width, columns = activation
    if columns >= 16 and width > 16:
        return NvFp4ShortWmmaConfig(
            width, columns, pair_partials(m, columns), small_wmma_rows(m, n, k)
        )
    if columns:
        return NvFp4DotConfig(width, columns, prefetch_dot(m, n, k, columns))
    return NvFp4WmmaSchedule(
        _select_wmma(m, n, k, bf16_conversion=True), width, overlap_rows(m, n, k)
    )


def interleave_local_k(n: int, k: int, config: NvFp4GemmConfig) -> bool:
    """Assign adjacent K stages to cooperating waves on small output tiles."""
    if (
        config.split_k != 1
        or config.workgroup_split_k == 1
        or k % (config.stage_k * config.workgroup_split_k)
        or config.group_tile_m > 32
    ):
        return False
    if 512 < n <= 1024:
        return (
            config.group_tile_m == 32
            and config.stage_k == 64
            and config.workgroup_split_k == 4
            and 3072 <= k <= 7168
        )
    if k == 32768:
        return 2048 <= n <= 8192
    return 2048 < n <= 8192 and 6144 <= k <= 14336


def activation_counter_count(
    config: NvFp4GemmConfig | NvFp4RowSplitConfig, m: int, n: int, k: int, width: int
) -> int:
    """Clear four split-K counters per lane when one conversion grid covers them."""
    if isinstance(config, NvFp4RowSplitConfig) or config.split_k == 1:
        return 0
    count = config.output_groups(m, n) * config.group_threads
    return count if count <= 4 * m * (k // width) else 0


def _register_tile(rows: int, slices: int, depth: int = 64) -> NvFp4GemmConfig:
    # Each wave handles the same 16 columns and reduces a different K slice.
    return NvFp4GemmConfig(
        rows,
        16,
        depth,
        1,
        1,
        k_unroll=1 if depth == 128 else 2,
        right_in_registers=True,
        workgroup_split_k=slices,
    )


def _narrow(m: int, n: int, k: int) -> NvFp4GemmConfig:
    if (n, k) == (576, 7168) and 48 <= m <= 64:
        return replace(_register_tile(32, 4, 128), k_unroll=2)
    # Small grids need more K workers per output tile. As M grows, spend
    # those waves on independent rows instead and reuse weights across them.
    if n <= 256:
        if m <= 64:
            return _register_tile(16, 16)
        if m <= 128:
            return _register_tile(16, 8, 128)
        if m <= 256:
            return _register_tile(32, 8)
        if m <= 512:
            return _register_tile(32, 4, 128)
        if m <= 1024:
            return NvFp4GemmConfig(
                32, 32, 64, 1, 2, workgroup_split_k=4, lds_mode="lanes"
            )
    else:
        if m <= 32:
            return _register_tile(16, 8, 128)
        if m <= 128:
            return _register_tile(32, 8 if m <= 64 else 4)
        if m <= 256:
            return _register_tile(32, 8, 128)
    return NvFp4GemmConfig(64, 32, 64, 2, 1, workgroup_split_k=2, lds_mode="lanes")


def _short_stage(n: int, k: int) -> bool:
    return 14848 <= n <= 16896 and 3072 <= k <= 8192


def stream_activation(m: int, n: int, k: int, *, chunk: bool = False) -> bool:
    """Stream BF16 reads to favor reuse of the converted FP8 rows."""
    if (n, k) == (576, 7168):
        if chunk:
            return m == 1024 or m >= 1280
        return 320 <= m <= 448 or 576 < m <= 960 or m > 1024
    if (n, k) == (96, 5120):
        return 448 <= m <= 1280 or 2048 < m < 2688
    if 512 <= m <= 2048 and 2048 <= n <= 8192 and k <= 8192:
        return True
    if not 33 <= m <= 64 or n % 64:
        return False
    if _short_stage(n, k):
        return m >= 56
    return 4096 <= n <= 5120 and (k >= 14336 or (m >= 48 and n >= 4608 and k >= 6144))


def _deep_projection(n: int, k: int) -> bool:
    return n == 6656 and k in (19968, 33280)


def _aligned(m: int, n: int, k: int, bf16_conversion: bool) -> NvFp4GemmConfig:
    deep = bf16_conversion and _deep_projection(n, k)
    # Avoid a second, mostly empty M128 tile. K64 keeps the live operands
    # small enough for one wave to cover up to eleven row fragments.
    if (
        bf16_conversion
        and 128 < m <= 192
        and n >= 4096
        and n % 64 == 0
        and k >= 4096
        and k % 512 == 0
    ):
        # Once a tile would need twelve fragments, use two M96 tiles.
        single = m <= 176
        if n > 8192:
            splits, cache = 1, 0
        elif single and deep and k == 19968:
            splits, cache = 8, 5
        else:
            splits, cache = (4 if single or deep else 2), 1
        return NvFp4GemmConfig(
            (m + 15) // 16 * 16 if single else 96,
            64,
            64 if single else 128,
            1,
            4,
            split_k=splits,
            k_unroll=1,
            left_in_registers=False,
            lds_mode="swizzle",
            right_cache_modifier=cache,
        )
    # With 18 column tiles, trade K partitions for row waves as the
    # KV-A grid grows. Keep the 128-row tile near 1,280 rows.
    if (n, k) == (576, 7168) and (128 < m <= 1088 or 1280 < m <= 1536):
        if m <= 608:
            return NvFp4GemmConfig(
                32, 32, 64, 1, 1, workgroup_split_k=4, lds_mode="lanes"
            )
        return NvFp4GemmConfig(
            64,
            32,
            64,
            2,
            1,
            traversal_group_m=4,
            k_unroll=2 if 960 < m <= 1024 else 1,
            workgroup_split_k=2,
            lds_mode="lanes",
        )
    if n <= 1024 and (n <= 256 or m <= 1024):
        tile = _narrow(m, n, k)
        if bf16_conversion and (n, k) == (576, 7168) and 16 < m <= 128:
            # Only the first two KV-A grids benefit from the same hint
            # for FP8 rows and packed weights.
            return replace(
                tile, left_cache_modifier=5 if m < 48 else 0, right_cache_modifier=5
            )
        return tile
    if m <= 16:
        if n <= 2048:
            tile = _register_tile(16, 8)
        elif k >= 24576 and n <= 8192:
            return _register_tile(16, 2, 128)
        else:
            tile = _register_tile(16, 2 if n <= 7168 or n >= 32768 else 1)
        if 2048 <= n <= 8192 and 3072 < k <= 8192:
            # Overlap four slices in the middle of the grid range. These
            # shorter reductions need only one K stage per loop iteration.
            if 5120 < n <= 7168:
                tile = replace(tile, workgroup_split_k=4, k_unroll=1)
            return replace(tile, right_cache_modifier=6)
        return tile
    if m <= 32:
        # Trade column waves for K partitions while keeping four waves.
        wide = n >= 24576 and k >= 4096
        if wide or (2048 <= n <= 8192 and (k >= 8192 or (n >= 5120 and k > 3072))):
            split = 1
            if (wide and n < 32768) or (k >= 8192 and n <= 5120):
                split = 4 if n == 2048 else 2
            return NvFp4GemmConfig(
                32,
                64 // split,
                128,
                1,
                4 // split,
                workgroup_split_k=split,
                k_unroll=1,
                left_in_registers=False,
                lds_mode="swizzle",
                right_cache_modifier=0 if n >= 32768 else 6,
            )
        if n <= 4096 or k <= 2048:
            return _register_tile(32, 4 if n <= 2048 else 2)
        if n <= 8192 or n >= 24576:
            return NvFp4GemmConfig(
                32, 32, 64, 1, 2, workgroup_split_k=2, lds_mode="lanes"
            )
        return NvFp4GemmConfig(32, 64, 64, 1, 4)
    # Aim for at least 128 workgroups on a single row tile. Global
    # reduction pays off when K is deep enough to amortize the scratch.
    split_k = 1
    if m <= 64:
        if n <= 2048:
            split_k = 4
        elif deep:
            split_k = 4 if k == 33280 else 2
        elif n <= 5120 and k >= 6144:
            split_k = 2
    if m <= 64 and n % 64 == 0:
        mid = 4608 <= n <= 5120
        # Global split-K pays off here when conversion covers the clear.
        split = bf16_conversion and mid and k == 2048
        # With one row tile, split K locally across two pairs of waves.
        # Each wave covers 32 rows and reuses two K64 buffers for weights.
        if (
            bf16_conversion
            and not split
            and (
                (4096 < n <= 5120 and k < 6144)
                or (6144 < n <= 7168 and k <= 16384 and k != 8192)
            )
        ):
            return NvFp4GemmConfig(
                64,
                32,
                64,
                2,
                1,
                workgroup_split_k=2,
                lds_mode="swizzle",
                lds_buffers=2,
                right_cache_modifier=6,
            )
        # Three WMMA row fragments cover 33–48 tokens. On wide
        # grids, shorten K to increase the number of resident groups.
        if (
            bf16_conversion
            and m <= 48
            and n <= 22528
            and (split or n > 5120 or k >= 6144)
        ):
            return NvFp4GemmConfig(
                48,
                64,
                64 if n > 14336 else 128,
                1,
                4,
                split_k=2 if split else split_k,
                k_unroll=1,
                left_in_registers=False,
                lds_mode="swizzle",
                right_cache_modifier=6,
            )
        # Near 256 workgroups, let each wave cover all rows and 16
        # columns. Unroll two K64 stages to limit LDS usage.
        short_stage = _short_stage(n, k)
        narrow = (mid and not split and k in (2048, 3072, 5120)) or (
            n == 3072 and k == 5120
        )
        # At these widths a single row wave reuses each weight
        # fragment across all 64 rows and produces 16 columns.
        full_height = bf16_conversion and (
            8192 < n <= 12288
            or (
                12288 < n <= 14336
                and 3072 <= k <= 8192
                and k % (512 if k < 5120 else 1024) == 0
            )
            or (n == 8192 and k < 3072)
            or (16896 < n <= 22528 and 3072 < k <= 4096)
        )
        if (
            full_height
            or short_stage
            or narrow
            or (k == 2048 and 2048 <= n <= 12288)
            or (k == 3072 and 4096 <= n <= 8192)
        ):
            return NvFp4GemmConfig(
                64,
                32 if narrow else 64,
                64 if short_stage else 128,
                4 if narrow else 1,
                1 if narrow else 4,
                split_k=2 if split else 1,
                k_unroll=2 if short_stage else 1,
                left_in_registers=False,
                lds_mode="swizzle",
                right_cache_modifier=6,
            )
    # Six WMMA row fragments cover 65–96 tokens. Keep one row tile
    # and add K partitions where the column grid alone is too small.
    if bf16_conversion and 64 < m <= 96 and n % 64 == 0:
        if n <= 2048:
            split_k = 4
            short = k < 7168 or k % 512 != 0
        elif n <= 5120 or (n <= 8192 and k >= 5120):
            split_k = 2
            # K64 bounds register use with narrow activation loads.
            short = n <= 4096 or n == 8192 or k <= 3072
        else:
            short = False
        stream = (n <= 2048 and k <= 8192) or (split_k == 2 and k <= 4096)
        return NvFp4GemmConfig(
            96,
            64,
            64 if short else 128,
            2,
            2,
            split_k=split_k,
            k_unroll=1,
            left_in_registers=False,
            lds_mode="swizzle",
            right_cache_modifier=6 if stream else 0,
        )
    # Use one full-height tile to avoid decoding weights twice. For deep
    # reductions two K partitions supply the missing parallelism.
    tall = 64 < m <= 128 and 2048 < n <= 8192 and n % 64 == 0 and k >= 4096
    if bf16_conversion and 96 < m <= 128 and n <= 2048 and n % 64 == 0 and k >= 5120:
        tall = True
    small_grid = m <= 128 and (n <= 2048 or 4096 < n < 8192)
    if split_k > 1 or (small_grid and not tall) or (m <= 64 and n >= 24576):
        cache = split_k > 1 or (small_grid and m <= 64 and 4096 <= k <= 8192)
        return NvFp4GemmConfig(
            64,
            64,
            128,
            1,
            4,
            split_k=split_k,
            k_unroll=1,
            left_in_registers=False,
            lds_mode="swizzle",
            right_cache_modifier=6 if cache else 0,
        )
    rows = 64 if m <= 64 else 128
    depth = 64 if m <= 64 and k <= 3072 else 128
    split_k = 2 if tall and k >= 5120 else 1
    # A single M128 tile gives only 72 or 104 column blocks on these grids.
    if tall and bf16_conversion:
        if deep or (n, k) == (4608, 6656):
            split_k = 4
        elif (n, k) == (6656, 4096):
            split_k = 2
    return NvFp4GemmConfig(
        rows,
        64,
        depth,
        2,
        2,
        4,
        split_k=split_k,
        k_unroll=1,
        left_in_registers=False,
        lds_mode="swizzle",
        right_cache_modifier=6 if m <= 64 or m >= 1024 or (tall and k == 4096) else 0,
    )


def _select_wmma(
    m: int, n: int, k: int, *, bf16_conversion: bool
) -> NvFp4GemmConfig | NvFp4RowSplitConfig:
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
    if m == 8196 and (n, k) in ((5120, 17408), (17408, 5120)):
        return NvFp4RowSplitConfig(8192, _tile(8192, n, k), _tile(16, n, k))
    return _tile(m, n, k, bf16_conversion)


def _tile(m: int, n: int, k: int, bf16_conversion: bool = False) -> NvFp4GemmConfig:
    # The unmerged gate has its own row traversal. Merged gate/up uses the
    # actual output width and follows the same grid rules as other MLPs.
    gate = (n, k) == (17408, 5120)
    if not gate and k >= 2048 and k % 256 == 0 and n % 32 == 0:
        tile = _aligned(m, n, k, bf16_conversion)
        if not bf16_conversion or n < 2048 or n % 64:
            return tile
        # Cover five row fragments per wave, keeping the 96-row grid's
        # K partitions intact. Each partition must have full K128 stages.
        if 64 < m <= 80 and k % (128 * tile.split_k) == 0:
            return replace(
                tile,
                group_tile_m=80,
                stage_k=128,
                waves_per_group_m=1,
                waves_per_group_n=4,
                right_cache_modifier=1 if n <= 8192 and k <= 8192 else 5,
            )
        # Use non-temporal reads for a single row tile. Wider grids and
        # deep reductions favor mixed temporal and non-temporal reads.
        if 16 < m <= 64:
            wide = n >= (30720 if m <= 32 else 20480)
            return replace(tile, right_cache_modifier=5 if wide else 1)
        if 64 < m <= 96 and tile.right_cache_modifier == 6:
            return replace(tile, right_cache_modifier=1)
        if (
            m <= 128
            or (m <= 512 and 12288 <= k <= 17408)
            or (1024 <= m <= 1280 and n <= 8192 and k <= 8192)
        ):
            return replace(tile, right_cache_modifier=5)
        return tile

    if m <= 16:
        return NvFp4GemmConfig(
            group_tile_n=16,
            waves_per_group_n=1,
            right_in_registers=True,
            wave_groups_n=4 if gate and m > 1 else 1,
        )
    if m <= 32:
        return NvFp4GemmConfig(32, 64, 64, 1, 4)
    if m <= 64:
        return NvFp4GemmConfig(
            64, 64, 64, 2, 2, lds_mode="lanes" if m == 64 else "padding"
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
    return NvFp4GemmConfig(
        128,
        64,
        128 if gate else 64,
        2,
        2,
        4,
        k_unroll=1,
        left_in_registers=False,
        lds_mode="swizzle",
    )


# Seven 256-row tiles give 63 workgroups of 64 columns on KV-A.
_KV_MIXED = NvFp4GemmConfig(
    256,
    64,
    128,
    4,
    2,
    k_unroll=1,
    left_in_registers=False,
    lds_mode="swizzle",
    right_cache_modifier=6,
)
_KV_SHORT = replace(_KV_MIXED, traversal_group_m=8)


def overlap_tile(m: int) -> NvFp4GemmConfig | None:
    """Use eight waves when the final 128-row grid can stay well filled."""
    tiles = (m + 127) // 128
    if tiles in (15, 16, 20):
        return _KV_SHORT
    return _KV_MIXED if tiles >= 24 or tiles in (21, 22) else None


def overlap_rows(m: int, n: int, k: int) -> tuple[int, ...]:
    """Sizes of consecutive row ranges in the KV-A prefill pipeline."""
    if (n, k) != (576, 7168) or m <= 1792:
        return ()

    tiles = (m + 127) // 128
    if overlap_tile(m) is None:
        # Four waves project nine or ten 128-row tiles in the first chunk.
        first = 1152 if tiles in (18, 19) else 1280
        return first, m - first

    # Index the initial conversion by the number of 128-row tiles left
    # over after full 1792-row chunks. Keep at least seven for the tail.
    prime = (7, 3, 3, 5, 4, 3, 3, 7, 6, 7, 7, 6, 6, 7)
    first = 256 * prime[tiles % 14]
    count = (tiles - first // 128 - 7) // 14
    last = m - first - count * 1792
    return (first,) + (1792,) * count + (last,)


def prefetch_dot(m: int, n: int, k: int, columns: int) -> bool:
    """Read the dot tile's weight groups together on small, full-wave grids."""
    if k % 512:
        return False
    if columns == 1:
        return k <= (4096 if m > 2 else 6144)
    # The K64 panels keep 32 weight words live per lane. Limit the
    # grid to 20,480 threads to keep the benefit of reading ahead.
    return columns == 16 and n <= 160 and k <= 6144 and m * n * k <= 5 * 1024**2


def pair_partials(m: int, columns: int) -> bool:
    """Pair the two N16 tiles per pass for long, fully fused projections."""
    return columns == 96 and m > 512


def small_wmma_rows(m: int, n: int, k: int) -> int:
    """Rows per fused WMMA block for short batches on deep projections."""
    if 5 <= m <= 8 and n % 32 == 0:
        if k == 7168 and 544 <= n <= 768:
            return 8
        if k == 8192 and 1024 <= n <= 2048:
            return 8
        if k == 2048 and n % 64 == 0 and (1024 <= n <= 3072 or 3840 <= n <= 5120):
            return 8
    if not (2 <= m <= 4 and 384 <= n <= 2048 and n % 16 == 0 and k in (7168, 8192)):
        return 0
    if m == 2:
        if k == 7168:
            return 2 if n > 512 else 0
        return 4 if n >= 768 else 0
    return 4


def _select_activation(m: int, n: int, k: int) -> tuple[int, int] | None:
    """BF16 values per thread and fused output columns (zero for separate WMMA)."""
    # Thirteen full waves convert each row and clear the split-K counters.
    if _deep_projection(n, k) and (49 <= m <= 64 or 97 <= m <= 192):
        return k // 416, 0
    if not 2048 <= k <= 32768 or k % 256 or m * k >= 2**31:
        return None
    rows = small_wmma_rows(m, n, k)
    if rows == 8:
        return (64 if k == 2048 else k // 64), 32
    if rows:
        if rows == 4 and 512 < n <= 704 and n % 32 == 0:
            return k // 128, 32
        return k * rows // 256, 16
    if n >= 1024 and n % 16 == 0:
        if k == 2048 and 3 <= m <= 16:
            min_n = 2560 if m == 3 else 2048
            if min_n <= n <= 6144 and n % 64 == 0:
                return 128, 64
            if m >= 4:
                return 128, 16
        if 9 <= m <= 16 and n % 32 == 0:
            if k in (3072, 4096):
                return 128, 32
            if k == 3840:
                return 96, 32
            # A further batch of 32 workgroups costs more than fusion
            # saves when only a few blocks occupy the last batch.
            if (
                k in (5120, 6144)
                and n <= 24576
                and (-n) % 1024 <= (256 if k == 5120 else 128)
            ):
                return (160 if k == 5120 and n >= 4096 else 128), 32
            if k in (7168, 8192) and 1536 <= n <= 2048:
                return 256, 32
            if k == 8192 and n == 1024:
                return 256, 32
    if n == 96 and k == 5120:
        # Six N16 workgroups per row tile. Double the rows per tile
        # after five eight-row tiles, then cover more columns.
        if 11 <= m <= 40:
            return 64, 16
        if 41 <= m <= 80:
            return 160, 16
        if 81 <= m <= 160:
            return 128, 32
        if 161 <= m <= 256:
            return 128, 48
        # Fuse the full projection near 32 full blocks and when the
        # separate converter and WMMA stop reusing cached activations.
        if 456 <= m <= 512 or m >= 2688:
            return 128, 96
    if k == 7168 and 9 <= m <= 16 and 320 <= n <= 1024 and n % 32 == 0:
        return 128, 32
    # Four lanes per row feed an eight-row WMMA. On narrow grids,
    # wait for enough outputs to amortize the full eight-row reduction.
    if n % 16 == 0 and 3 <= m <= 8:
        wide = n >= 1024
        if wide or (n >= 256 and m >= 4 and m * n >= 1280):
            if k == 6144:
                return (128 if not wide or (n >= 4096 and m <= 5) else 96), 16
            width = {
                3072: 96,
                3840: 80,
                4096: 128,
                5120: 160 if wide else 80,
                7168: 112,
                8192: 128 if wide else None,
            }.get(k)
            if width is not None:
                return width, 16
    # A dot workgroup converts the whole row. Keep this replicated work
    # small on wide grids and use larger column tiles as the grid grows.
    full_waves = k % 512 == 0
    if n % 16 == 0 and k <= (16384 if full_waves else 8192):
        columns = 0
        if n <= 1024:
            outputs = m * n
            if m <= 16 and outputs <= 3072 and outputs * k <= 20 * 1024**2:
                if outputs <= 96 and full_waves:
                    columns = 1
                elif outputs <= 384:
                    columns = 4
                elif outputs <= 768 or m <= 2:
                    columns = 8
                else:
                    columns = 16
        elif m <= 2:
            columns = 4 if m == 1 and k <= 8192 else 8
        elif m == 3 and k <= 4096 and full_waves:
            columns = 8 if n <= 6144 else 16
        if columns:
            # Avoid the latency spike at a 65536-thread dispatch on gfx1201.
            threads = (k + 511) // 512 * 32
            if m * n // columns * threads == 65536:
                columns *= 2
            if columns <= 16:
                return 16, columns
    # Avoid the same spike in the last four blocks before 65536 threads.
    if 125 <= m <= 128 and k == 32768:
        return 128, 0
    if 253 <= m <= 256 and k in (2048, 4096, 8192):
        return k // 128, 0
    if (n, k) == (576, 7168) and 960 < m <= 1024:
        return 32, 0
    if k == 7168 and 448 <= m <= 576:
        return 32, 0
    if k == 2048:
        return 8, 0
    widths = (16, 8) if k <= 7168 else (32, 64)
    for width in widths:
        if k % (32 * width) == 0 and k // width <= 544:
            return width, 0
    return None

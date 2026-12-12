# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, replace
from functools import lru_cache

from vllm.utils.math_utils import cdiv

NVFP4_GROUP_SIZE = 16


@dataclass(frozen=True)
class NvFp4GemvConfig:
    columns: int
    k_tiles: int
    warps: int
    independent_accumulators: bool = False
    stages: int = 1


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
    b_lds_mode: str = "padding"
    gemv_columns: int = 0
    vector_gemv: NvFp4GemvConfig | None = None
    lanes_per_column: int = 0
    workgroup_split_k: int = 1
    palette_in_lds: bool = False
    paired_weight_loads: bool = False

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


def _split_k(
    config: NvFp4GemmConfig,
    m: int,
    n: int,
    k: int,
    target_blocks: int,
    max_split: int,
) -> NvFp4GemmConfig:
    blocks = cdiv(m, config.block_m) * cdiv(n, config.block_n)
    split = min(max_split, 1 << (cdiv(target_blocks, blocks) - 1).bit_length())
    while split > 1 and k < 2 * split * config.stage_k:
        split //= 2
    return replace(config, split_k=split)


def select_decoded_matmul_config(
    m: int, n: int, k: int, num_cu: int
) -> tuple[int, bool]:
    """Choose row chunks and whether to batch GEMMs sharing decoded weights."""
    if (
        6144 <= m <= 10240
        and m % 2048 == 0
        and 4 * num_cu <= n <= 7 * num_cu
        and n % 16 == 0
        and 4608 <= k <= 5632
        and k % 512 == 0
    ):
        return 2048, False
    if (
        2048 <= m <= 8192
        and m % 1024 == 0
        and 24 * num_cu <= n <= 32 * num_cu
        and n % 64 == 0
        and 6144 <= k <= 8192
        and k % 512 == 0
        and (n > 26 * num_cu or k == 7168)
    ):
        if n == 32 * num_cu:
            return (512, True) if k == 7168 else (0, False)
        if m >= 6144 and 6656 <= k <= 7680:
            return 512, True
        return 1024, False
    return 0, False


def _select_vector_gemv(n: int, k: int, num_cu: int) -> NvFp4GemvConfig | None:
    if k % 128:
        return None
    if 5 * num_cu <= n <= 7 * num_cu and n % 16 == 0 and 3840 <= k <= 4096:
        # Use one workgroup per column to fill the GPU for a small output.
        return NvFp4GemvConfig(1, 64, 2)
    if n % 64 or n <= 32 * num_cu:
        return None
    if (128 * num_cu <= n <= 448 * num_cu and 12288 <= k <= 32768) or (
        1472 * num_cu <= n <= 2816 * num_cu and 4096 <= k <= 8192
    ):
        # Read full 64-column panels when there is enough work per panel.
        return NvFp4GemvConfig(64, 4, 4, stages=3)
    if 64 * num_cu <= n < 128 * num_cu and 4096 <= k <= 8192:
        return NvFp4GemvConfig(8, 8, 1, independent_accumulators=True, stages=2)
    if 224 * num_cu <= n <= 320 * num_cu and 2048 <= k <= 3072:
        if k == 2048 and n <= 256 * num_cu:
            return NvFp4GemvConfig(8, 16, 4, independent_accumulators=True)
        return NvFp4GemvConfig(16, 4, 1, stages=3)
    if (
        (n <= 64 * num_cu and 6144 <= k <= 8192)
        or (128 * num_cu <= n < 1472 * num_cu and 3584 <= k <= 8192)
        or (768 * num_cu <= n <= 896 * num_cu and 2816 <= k <= 3328)
    ):
        # More K tiles per workgroup reduce loop overhead for mid-sized panels.
        return NvFp4GemvConfig(8, 16, 4, independent_accumulators=True, stages=3)
    return None


@lru_cache(maxsize=512)
def select_config(
    m: int, n: int, k: int, num_cu: int, *, bf16_aligned: bool = False
) -> NvFp4GemmConfig | NvFp4RowSplitConfig | None:
    """Pick a dot or WMMA schedule, or decode once for narrow, long prefill."""
    if bf16_aligned:
        narrow_prefill = _select_narrow_prefill(m, n, k, num_cu)
        if narrow_prefill is not None:
            return narrow_prefill
        small_m = _select_small_m_config(m, n, k, num_cu)
        if small_m is not None:
            return small_m
        chunk_rows, _ = select_decoded_matmul_config(m, n, k, num_cu)
        if chunk_rows:
            return None
        wide_tile_n = 0
        if (
            2048 <= m <= 3072
            and m % 256 == 0
            and 280 * num_cu <= n <= 308 * num_cu
            and n % 256 == 0
            and k == 4096
        ) or (
            4096 <= m <= 8192
            and m % 256 == 0
            and 224 * num_cu <= n <= 288 * num_cu
            and n % 256 == 0
            and 28672 <= k <= 34816
            and k % 1024 == 0
        ):
            wide_tile_n = 256
        elif (
            6144 <= m <= 8192
            and m % 128 == 0
            and 256 * num_cu <= n <= 336 * num_cu
            and n % 512 == 0
            and k in (4096, 6144)
        ):
            wide_tile_n = 512
        if wide_tile_n:
            # A wider column tile reuses the staged activations across more waves.
            return NvFp4GemmConfig(
                group_tile_m=128,
                group_tile_n=wide_tile_n,
                stage_k=32,
                waves_per_group_m=2,
                waves_per_group_n=wide_tile_n // 64,
                traversal_group_m=4,
                k_unroll=1,
                left_in_registers=False,
                paired_weight_loads=True,
            )
        if (
            m >= 512
            and m % 256 == 0
            and n % 128 == 0
            and (
                192 * num_cu <= n <= 208 * num_cu
                and 12288 <= k <= 16384
                and k % 512 == 0
                or m >= 6144
                and 80 * num_cu <= n <= 104 * num_cu
                and k == 8192
            )
        ):
            # A shorter row tile reduces accumulator pressure in a narrow grid.
            paired_loads = k == 8192 and m <= 10240
            narrow_k_band = (
                192 * num_cu <= n <= 208 * num_cu
                and 12288 <= k <= 16384
                and k % 512 == 0
            )
            # At 512 rows the wider tile spills accumulators; one column wave
            # with a two-stage K unroll keeps the same weight reuse at lower cost.
            short_tile = m == 512 and narrow_k_band
            return NvFp4GemmConfig(
                group_tile_m=128,
                group_tile_n=64 if short_tile else 128,
                stage_k=64,
                waves_per_group_m=4,
                waves_per_group_n=1 if short_tile else 2,
                traversal_group_m=4,
                k_unroll=2 if short_tile else (4 if m <= 2048 or paired_loads else 2),
                left_in_registers=short_tile,
                palette_in_lds=paired_loads and not short_tile,
                paired_weight_loads=paired_loads or short_tile,
            )
    config = _select_gemm_config(m, n, k, num_cu, bf16_aligned=bf16_aligned)
    if (
        bf16_aligned
        and isinstance(config, NvFp4GemmConfig)
        and 112 <= m <= 128
        and 224 * num_cu <= n <= 288 * num_cu
        and n % 64 == 0
        and 2048 <= k <= 2560
        and k % 256 == 0
    ):
        return replace(config, palette_in_lds=True)
    if m == 1 and isinstance(config, NvFp4GemmConfig) and not config.gemv_columns:
        vector_gemv = _select_vector_gemv(n, k, num_cu)
        if vector_gemv is not None:
            return replace(config, vector_gemv=vector_gemv)
    return config


def _select_small_m_config(
    m: int, n: int, k: int, num_cu: int
) -> NvFp4GemmConfig | None:
    tiny = n <= 8 * num_cu
    short_projection = tiny and k <= 5632
    split_k_in_workgroup = (
        short_projection
        and n >= 2 * num_cu
        and k >= 4096
        and k % 256 == 0
        and (k % 512 == 0 or 4 * num_cu < n <= 7 * num_cu)
    )
    max_crossover_rows = 64 if split_k_in_workgroup else 32 if short_projection else 16
    if m > max_crossover_rows or n % 16 or k % 128 or k < 2048:
        return None

    small_grid_deep_k = 128 * num_cu <= n < 192 * num_cu and k > 8192
    if tiny:
        max_dot_rows = 16 if short_projection else 8
        if split_k_in_workgroup:
            if k % 512:
                max_dot_rows = 20
            elif n > 6 * num_cu:
                # Three full four-row dot tiles can still beat the WMMA tail.
                max_dot_rows = 12 if m == 12 else 8
            elif k == 4096:
                if n < 3 * num_cu:
                    max_dot_rows = 28
                elif n < 4 * num_cu:
                    max_dot_rows = 20
            else:
                # Start with 32 dot rows for three WMMA column tiles. Each extra
                # column tile moves the switch four rows earlier.
                max_dot_rows = min(32, max(16, 32 - 4 * (n // 16 - 3)))
    elif n <= 16 * num_cu:
        max_dot_rows = 6
    elif n <= 32 * num_cu:
        max_dot_rows = 5 if n >= 19 * num_cu and 6656 <= k <= 6912 else 4
    elif small_grid_deep_k:
        max_dot_rows = 4
    elif (
        384 * num_cu <= n <= 640 * num_cu
        and 3072 <= k <= 4096
        or 384 * num_cu <= n <= 448 * num_cu
        and k >= 24576
    ):
        max_dot_rows = 2
    elif (
        k > 8192
        and k % 1024
        or 128 * num_cu <= n < 384 * num_cu
        and 3072 <= k <= 4096
        or 192 * num_cu <= n < 224 * num_cu
        and 12288 <= k <= 16384
    ):
        max_dot_rows = 3
    elif (
        n <= 128 * num_cu
        and k >= 8192
        or 704 * num_cu <= n < 1024 * num_cu
        and k == 3072
        or n >= 1024 * num_cu
        and k <= 4096
        or 672 * num_cu <= n < 768 * num_cu
        and 4608 <= k <= 5120
    ):
        max_dot_rows = 7
    else:
        max_dot_rows = 6
    if m > max_dot_rows:
        if split_k_in_workgroup:
            return NvFp4GemmConfig(
                group_tile_n=16,
                waves_per_group_n=1,
                workgroup_split_k=8,
                k_unroll=1,
                palette_in_lds=True,
            )
        return _select_crossover_wmma(m, n, k, num_cu)

    tile_m = 1 << (m - 1).bit_length()
    if tiny and m > 4:
        tile_m = 4
    dot = NvFp4GemmConfig(
        group_tile_m=tile_m,
        group_tile_n=8,
        stage_k=512,
        waves_per_group_n=4,
        k_unroll=1,
        right_in_registers=True,
        b_lds_mode="baseline",
        lanes_per_column=4,
    )
    if m == 1:
        return _select_dot_decode(dot, n, k, num_cu)
    if tiny:
        if 5 <= m <= 8 and not short_projection:
            return replace(
                dot,
                group_tile_m=8,
                group_tile_n=2,
                stage_k=4096,
                waves_per_group_n=8,
                lanes_per_column=16,
                k_unroll=2,
                right_cache_modifier=2,
            )
        if 13 <= m <= 16 and m % 4:
            return replace(
                dot,
                group_tile_m=8,
                group_tile_n=2,
                stage_k=1024,
                lanes_per_column=16,
                k_unroll=2,
                right_cache_modifier=2,
            )
        return replace(
            dot,
            group_tile_n=4,
            stage_k=1024,
            waves_per_group_n=8 if m >= 9 else 4,
            lanes_per_column=8,
            k_unroll=1 if m >= 9 else 2,
            right_cache_modifier=2,
        )
    if n <= 48 * num_cu:
        return replace(dot, group_tile_n=4, lanes_per_column=8)
    if m == 4 and n <= 64 * num_cu and 6144 <= k <= 8192 and k % 256 == 0:
        return replace(dot, waves_per_group_n=8, right_cache_modifier=2)
    if m >= 5 and n <= 64 * num_cu and 5632 <= k <= 8192:
        return replace(dot, stage_k=1024, waves_per_group_n=8, right_cache_modifier=2)
    if small_grid_deep_k:
        return replace(
            dot,
            group_tile_n=4,
            stage_k=1024,
            waves_per_group_n=8,
            lanes_per_column=8,
            right_cache_modifier=2,
        )
    if m >= 5 and (k % 512 == 256 or n >= 672 * num_cu and k <= 5632):
        return replace(dot, stage_k=256, right_cache_modifier=2)
    if n >= 1408 * num_cu:
        return replace(dot, stage_k=256)
    return dot


def _select_narrow_prefill(
    m: int, n: int, k: int, num_cu: int
) -> NvFp4GemmConfig | None:
    if (
        28 * num_cu <= n <= 60 * num_cu
        and n % 16 == 0
        and 6144 <= k <= 7936
        and k % 256 == 0
    ):
        if k % 512 and n <= 48 * num_cu:
            # Dot tiles process a partial final K stage in this band.
            first_split_k_row = 3 if n >= 36 * num_cu else 5
        elif n <= 32 * num_cu:
            first_split_k_row = 17
        elif n <= 48 * num_cu:
            first_split_k_row = 6
        else:
            first_split_k_row = 6 if k % 512 else 7
        last_split_k_row = 144 if n <= 58 * num_cu else 96
        workgroup_split_k = 4
        if m > 64 and k == 7936 and n % 64 == 0:
            workgroup_split_k = 2
            last_split_k_row = 96 if 38 * num_cu <= n <= 42 * num_cu else 64
        if first_split_k_row <= m <= last_split_k_row:
            # Reduce equal K slices within each 16-column tile.
            return NvFp4GemmConfig(
                group_tile_m=32 if m >= 64 or m % 32 == 0 else 16,
                group_tile_n=16,
                waves_per_group_n=1,
                workgroup_split_k=workgroup_split_k,
                palette_in_lds=True,
                paired_weight_loads=True,
            )
    if (
        96 <= m <= 144
        and m % 16 == 0
        and 4 * num_cu <= n <= 7 * num_cu
        and n % 16 == 0
        and 5120 <= k <= 6144
        and k % 512 == 0
    ):
        # Use one workgroup per tile and reduce its K slices in LDS.
        cache_palette = m <= 128 and n <= 5 * num_cu
        return NvFp4GemmConfig(
            group_tile_n=16,
            waves_per_group_n=1,
            workgroup_split_k=8,
            k_unroll=1 if cache_palette else 2,
            palette_in_lds=cache_palette,
        )
    if (
        384 <= m <= 768
        and m % 32 == 0
        and 4 * num_cu <= n <= 7 * num_cu
        and n % 16 == 0
        and 4608 <= k <= 5632
        and k % 256 == 0
        and (n <= 6 * num_cu or k == 4608)
        and (m != 640 or n % 32 != 0 or k <= 5120)
    ):
        return NvFp4GemmConfig(
            group_tile_m=32,
            group_tile_n=16,
            waves_per_group_n=1,
            workgroup_split_k=4,
            k_unroll=1,
            palette_in_lds=True,
            paired_weight_loads=True,
        )
    if (
        448 <= m <= 640
        and m % 64 == 0
        and 4 * num_cu <= n <= 7 * num_cu
        and n % 32 == 0
        and 5120 <= k <= 6144
        and k % 256 == 0
    ):
        # Reuse the palette across each short K split.
        shorter_m_tile = m == 512 or (m == 448 and n <= 5 * num_cu)
        return NvFp4GemmConfig(
            group_tile_m=32 if shorter_m_tile else 64,
            group_tile_n=32,
            waves_per_group_m=1 if shorter_m_tile else 2,
            waves_per_group_n=2 if shorter_m_tile else 1,
            split_k=4,
            palette_in_lds=True,
        )
    if (
        448 <= m <= 544
        and m % 32 == 0
        and 24 * num_cu <= n <= 32 * num_cu
        and n % 64 == 0
        and 6144 <= k <= 8192
        and k % 256 == 0
    ) or (
        112 <= m <= 128
        and 96 * num_cu <= n <= 112 * num_cu
        and n % 64 == 0
        and 8192 <= k <= 9216
        and k % 512 == 0
    ):
        # A taller M tile amortizes weight decode across more rows.
        return NvFp4GemmConfig(
            group_tile_m=128,
            group_tile_n=32,
            waves_per_group_m=4,
            waves_per_group_n=1,
            traversal_group_m=4,
            palette_in_lds=True,
        )
    return None


def _select_crossover_wmma(
    m: int, n: int, k: int, num_cu: int
) -> NvFp4GemmConfig | None:
    # A 128-K stage amortizes decode over the full WMMA row tile.
    if n <= 8 * num_cu and k <= 5632:
        if n < 4 * num_cu or (n < 6 * num_cu and k > 5120):
            return None
        config = NvFp4GemmConfig(
            group_tile_n=16,
            stage_k=128,
            waves_per_group_n=1,
        )
        return _split_k(config, m, n, k, 6 * num_cu, 8)
    if k < 4096 and k % 256:
        return NvFp4GemmConfig() if 448 * num_cu <= n <= 640 * num_cu else None
    if n < 16 * num_cu or (
        k > 16384 and not (384 * num_cu <= n <= 448 * num_cu and 24576 <= k <= 32768)
    ):
        return None
    narrow_tile = (
        n >= 1024 * num_cu
        and k <= 4096
        or 32 * num_cu < n <= 64 * num_cu
        and n % 32 == 16
        and 6144 <= k <= 8192
        or 192 * num_cu <= n < 224 * num_cu
        and k >= 12288
        or 672 * num_cu <= n < 768 * num_cu
        and 4608 <= k <= 5120
    )
    config = NvFp4GemmConfig(
        group_tile_n=16 if narrow_tile else 32,
        stage_k=128,
        waves_per_group_n=1 if narrow_tile else 2,
    )
    return _split_k(config, m, n, k, 6 * num_cu, 8 if n < 48 * num_cu else 2)


def _select_dot_decode(
    dot: NvFp4GemmConfig, n: int, k: int, num_cu: int
) -> NvFp4GemmConfig:
    dot = replace(dot, right_cache_modifier=2)
    if n <= 8 * num_cu:
        return replace(
            dot, group_tile_n=2, stage_k=1024, lanes_per_column=16, k_unroll=2
        )
    if 128 * num_cu <= n < 1024 * num_cu and k % 512 == 256:
        return replace(dot, group_tile_n=16, stage_k=256, waves_per_group_n=2)
    if k >= 12288 and n > 64 * num_cu:
        short_stage = k % 2048 != 0
        return replace(
            dot,
            stage_k=512 if short_stage else 1024,
            lanes_per_column=4 if short_stage else 8,
            waves_per_group_n=8,
            k_unroll=2,
        )
    if 64 * num_cu <= n < 384 * num_cu or n >= 1024 * num_cu and k <= 4096:
        deep_stage = 3072 < k <= 8192 and n < 384 * num_cu
        return replace(
            dot,
            group_tile_n=4,
            lanes_per_column=8,
            waves_per_group_n=4 if k <= 3072 else 8,
            stage_k=2048 if deep_stage else 1024,
            k_unroll=2 if n < 128 * num_cu and k % 4096 == 0 else 1,
        )
    return replace(
        dot, waves_per_group_n=8, stage_k=512 if n >= 1024 * num_cu else 1024
    )


def _select_gemm_config(
    m: int, n: int, k: int, num_cu: int, *, bf16_aligned: bool = False
) -> NvFp4GemmConfig | NvFp4RowSplitConfig | None:
    if (m >= 1024 and n <= 24 * num_cu and k >= 4096) or (
        m >= 2048 and n <= 40 * num_cu and n % 128 == 64 and k >= 7168 and k % 1024 == 0
    ):
        # With few column tiles, tall prefill repeats the weight decode for
        # each row tile. A partial column tile adds padding to that work.
        return None

    if (
        512 <= m <= 640
        and 4 * num_cu <= n <= 6 * num_cu
        and n % 32 == 0
        and 5120 <= k <= 6144
        and k % 256 == 0
    ):
        # There are enough row tiles for a short split-K reduction to pay off.
        return NvFp4GemmConfig(
            group_tile_m=32,
            group_tile_n=32,
            stage_k=64,
            k_unroll=1,
            traversal_group_m=4,
            split_k=4,
            left_in_registers=False,
        )

    if m >= 512 and n <= 8 * num_cu and k >= 2048:
        # Narrow GEMMs cannot reuse much A across columns. At long M,
        # avoiding repeated decode and the split-K reduction pays off.
        return None
    if m >= 4096 and 192 * num_cu <= n <= 512 * num_cu and k == 2048:
        # Enough activation rows to amortize the decode on short projections.
        return None

    if (
        m == 1
        and 16 * num_cu < n <= 128 * num_cu
        and k >= 4096
        and k % 128 == 0
        and n % 16 == 0
    ):
        # Stage whole scale groups cooperatively when each workgroup has
        # one output-channel fragment and the grid benefits from K splits.
        config = NvFp4GemmConfig(
            group_tile_n=16,
            stage_k=128,
            waves_per_group_n=1,
            gemv_columns=8 if n <= 32 * num_cu and 6144 <= k <= 8192 else 0,
        )
        return _split_k(config, m, n, k, 8 * num_cu, 16)

    if (m <= 16 and n <= 32 * num_cu) or (m <= 64 and n <= 16 * num_cu):
        # A standard-width tile leaves too few workgroups at small M. Keep
        # narrow fragments in registers and use K splits to fill the GPU.
        config = NvFp4GemmConfig(
            group_tile_n=16,
            stage_k=128,
            waves_per_group_n=1,
            right_in_registers=True,
            b_lds_mode="baseline",
            gemv_columns=(
                2
                if m == 1
                and 3 * num_cu <= n <= 6 * num_cu
                and 4096 <= k <= 6144
                and k % 64 == 0
                else 0
            ),
        )
        return _split_k(config, m, n, k, 8 * num_cu, 16)

    if (
        112 <= m <= 128
        and n <= 32 * num_cu
        and n % 32 == 0
        and k >= 4096
        and k % 512 == 0
    ):
        config = NvFp4GemmConfig(
            group_tile_m=32,
            group_tile_n=32,
            stage_k=64,
        )
        if n <= 16 * num_cu:
            return _split_k(config, m, n, k, 4 * num_cu, 8)
        return _split_k(config, m, n, k, 12 * num_cu, 4)

    if n <= 16 * num_cu:
        if n % 32:
            # With a partial column tile, avoid cooperative LDS staging
            # across padded columns. A shorter K stage limits register pressure.
            config = NvFp4GemmConfig(
                group_tile_n=32,
                waves_per_group_n=1,
                right_in_registers=True,
                b_lds_mode="baseline",
            )
            return _split_k(config, m, n, k, 128 * num_cu, 16)
        config = NvFp4GemmConfig(
            group_tile_m=64,
            group_tile_n=32,
            stage_k=32,
            waves_per_group_n=1,
        )
        return _split_k(config, m, n, k, 4 * num_cu, 8)

    if m <= 16:
        if (
            m == 1
            and 192 * num_cu <= n <= 320 * num_cu
            and 12288 <= k <= 16384
            and k % 128 == 0
        ):
            return NvFp4GemmConfig(
                group_tile_n=16,
                stage_k=128,
                waves_per_group_n=1,
                k_unroll=1,
            )
        if (
            m == 1
            and 352 * num_cu < n < 384 * num_cu
            and 4096 <= k <= 6144
            and k % 256 == 0
        ):
            return NvFp4GemmConfig(
                group_tile_n=16,
                stage_k=128,
                waves_per_group_n=1,
                split_k=2,
                k_unroll=1,
            )
        if m == 1 and 384 * num_cu <= n <= 448 * num_cu and k >= 24576 and k % 128 == 0:
            return NvFp4GemmConfig(
                group_tile_n=32,
                stage_k=128,
                right_in_registers=True,
                b_lds_mode="baseline",
            )
        if (
            m == 1
            and (
                512 * num_cu <= n < 768 * num_cu or 1024 * num_cu <= n <= 1536 * num_cu
            )
            and 4096 <= k <= 6144
            and k % 128 == 0
        ):
            return NvFp4GemmConfig(
                group_tile_n=16,
                stage_k=128,
                waves_per_group_n=1,
            )
        if n >= 256 * num_cu and k <= 8192:
            return NvFp4GemmConfig(
                group_tile_n=32,
                stage_k=128,
                waves_per_group_n=2 if m == 1 and n <= 352 * num_cu else 1,
                gemv_columns=(
                    16
                    if m == 1
                    and 768 * num_cu <= n <= 832 * num_cu
                    and 5120 <= k <= 6144
                    and k % 1024 == 0
                    else 0
                ),
            )
        if k > 8192 and n >= 64 * num_cu:
            return _split_k(
                NvFp4GemmConfig(
                    group_tile_n=32,
                    waves_per_group_n=1,
                    right_in_registers=True,
                    b_lds_mode="baseline",
                ),
                m,
                n,
                k,
                12 * num_cu,
                2,
            )
        return _split_k(NvFp4GemmConfig(), m, n, k, 2 * num_cu, 4)

    if m <= 32 and n >= 64 * num_cu and k > 8192:
        return NvFp4GemmConfig(
            group_tile_m=32,
            waves_per_group_n=4,
            split_k=4,
            right_cache_modifier=2,
        )
    if m <= 48 and n < 64 * num_cu:
        config = NvFp4GemmConfig(
            group_tile_m=32,
            group_tile_n=32,
            waves_per_group_n=1,
            wave_groups_n=2,
        )
        return _split_k(config, m, n, k, 4 * num_cu, 4)
    if (
        56 <= m <= 64
        and 256 * num_cu <= n <= 384 * num_cu
        and n % 128 == 0
        and k >= 16384
        and k % 128 == 0
    ):
        # A deeper stage and two splits amortize long-K staging for one row tile.
        return NvFp4GemmConfig(
            group_tile_m=64,
            group_tile_n=128,
            waves_per_group_m=2,
            split_k=2,
        )
    if 112 <= m <= 128 and k % 128 == 0:
        split_prefill = (64 * num_cu <= n < 128 * num_cu and k >= 4096) or (
            256 * num_cu <= n <= 288 * num_cu and (8192 < k <= 16384 or k >= 28672)
        )
        if split_prefill:
            # Deep K benefits from splitting when the narrow column grid fits
            # in only a few waves of workgroups.
            config = NvFp4GemmConfig(
                group_tile_m=128,
                stage_k=32,
                waves_per_group_m=4,
                waves_per_group_n=1,
            )
            return _split_k(config, m, n, k, 8 * num_cu, 4)
        if 128 * num_cu <= n < 256 * num_cu and k >= 12288:
            # Power-of-two activation row strides favor LDS staging here.
            keep_a_in_registers = (
                bf16_aligned
                and m % 16 == 0
                and n % 64 == 0
                and k <= 20480
                and k % 256 == 0
                and k != 16384
            )
            return NvFp4GemmConfig(
                group_tile_m=64,
                waves_per_group_m=2,
                traversal_group_m=4,
                left_in_registers=keep_a_in_registers,
                paired_weight_loads=keep_a_in_registers,
            )
        if (192 * num_cu <= n <= 512 * num_cu and k >= 2048) or (
            n >= 1024 * num_cu and 4608 <= k <= 6144
        ):
            # Give a full row tile to one workgroup and increase K depth to
            # reduce the number of staging steps.
            if k <= 8192 and 256 * num_cu <= n <= 288 * num_cu:
                return NvFp4GemmConfig(
                    group_tile_m=128,
                    group_tile_n=32,
                    waves_per_group_m=2,
                    waves_per_group_n=1,
                )
            return NvFp4GemmConfig(
                group_tile_m=128,
                waves_per_group_m=4,
                waves_per_group_n=1,
            )
    if m <= 160 and n < 128 * num_cu:
        config = NvFp4GemmConfig(group_tile_m=32, stage_k=32)
        return _split_k(config, m, n, k, 12 * num_cu, 4)
    if m <= 160:
        if m <= 32:
            tile_m = 32
        elif 64 < m <= 96 or (m > 96 and n >= 512 * num_cu):
            tile_m = 128
        else:
            tile_m = 64
        config = NvFp4GemmConfig(
            group_tile_m=tile_m,
            stage_k=32,
            waves_per_group_m=2,
            waves_per_group_n=2 if tile_m == 128 else 1,
        )
        return _split_k(config, m, n, k, 2 * num_cu, 4)

    tail_rows = m % 256
    if (
        256 < m <= 2064
        and 0 < tail_rows <= 16
        and n >= 192 * num_cu
        and n % 64 == 0
        and k >= 12288
        and k % 64 == 0
    ):
        # Give a short tail its own schedule so it does not add a padded
        # 128- or 256-row tile to the deep-K prefill GEMM.
        split_row = m - tail_rows
        bulk = select_config(split_row, n, k, num_cu)
        tail = select_config(tail_rows, n, k, num_cu)
        if isinstance(bulk, NvFp4GemmConfig) and isinstance(tail, NvFp4GemmConfig):
            return NvFp4RowSplitConfig(split_row, bulk, tail)

    if m >= 1536 and 192 * num_cu <= n <= 512 * num_cu and k == 2048:
        # A smaller tile keeps more workgroups resident when K reuse is short.
        return NvFp4GemmConfig(
            group_tile_m=64,
            waves_per_group_m=2,
            traversal_group_m=4,
            paired_weight_loads=bf16_aligned and m % 64 == 0 and n % 64 == 0,
        )
    if m >= 2048 and 224 * num_cu <= n <= 320 * num_cu and k >= 28672:
        if bf16_aligned and m % 256 == 0 and m <= 3072 and n % 64 == 0 and k % 256 == 0:
            # Mid-sized deep-K prefills still have enough CUs to reuse the
            # wider tile, and a four-step unroll with a cached palette keeps
            # the long weight stream ahead of the WMMA pipeline.
            return NvFp4GemmConfig(
                group_tile_m=128,
                group_tile_n=128,
                waves_per_group_m=4,
                waves_per_group_n=2,
                traversal_group_m=4,
                k_unroll=4,
                left_in_registers=False,
                palette_in_lds=True,
                paired_weight_loads=True,
            )
        return NvFp4GemmConfig(
            group_tile_m=128,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            left_in_registers=False,
        )
    if 480 <= m <= 512 and k % 64 == 0:
        if 16 * num_cu < n <= 32 * num_cu and k >= 4096:
            return NvFp4GemmConfig(
                group_tile_m=64,
                waves_per_group_m=2,
                traversal_group_m=4,
            )
        if 80 * num_cu <= n < 128 * num_cu and 7168 <= k <= 10240:
            return NvFp4GemmConfig(
                group_tile_m=128,
                stage_k=32,
                waves_per_group_m=4,
                waves_per_group_n=1,
                traversal_group_m=4,
            )
        if 256 * num_cu <= n <= 512 * num_cu and 3072 <= k <= 4096:
            return NvFp4GemmConfig(
                group_tile_m=128,
                waves_per_group_m=4,
                waves_per_group_n=1,
                traversal_group_m=4,
            )
        if 384 * num_cu <= n <= 416 * num_cu and 26624 <= k <= 28672:
            paired_loads = (
                bf16_aligned and m % 16 == 0 and n % 128 == 0 and k % 256 == 0
            )
            return NvFp4GemmConfig(
                group_tile_m=128,
                group_tile_n=128,
                waves_per_group_m=2,
                waves_per_group_n=4,
                traversal_group_m=4,
                k_unroll=4 if paired_loads else 2,
                left_in_registers=False,
                paired_weight_loads=paired_loads,
            )
    if (
        1024 <= m <= 4096
        and 80 * num_cu <= n <= 112 * num_cu
        and 8192 <= k <= 10240
        and k % 64 == 0
    ):
        return NvFp4GemmConfig(
            group_tile_m=64,
            waves_per_group_m=2,
            traversal_group_m=4,
            paired_weight_loads=(
                bf16_aligned
                and m % 64 == 0
                and n % 64 == 0
                and k % 256 == 0
                and (m >= 1536 or k > 8192)
            ),
        )
    if 128 * num_cu <= n <= 512 * num_cu and k <= 4096 and m < 1024:
        # Short K leaves less time to amortize the large tiles' staging cost.
        if m <= 320 and n % 192 == 0:
            return NvFp4GemmConfig(
                group_tile_m=128,
                group_tile_n=192,
                stage_k=32,
                waves_per_group_m=2,
                waves_per_group_n=4,
                traversal_group_m=4,
                left_in_registers=False,
            )
        return NvFp4GemmConfig(
            group_tile_m=64,
            stage_k=32,
            waves_per_group_m=2,
            waves_per_group_n=1,
        )

    # Once the grid can fill the GPU without K splits, taller tiles amortize
    # NVFP4 decode. Prefer a smaller tile on short projections to keep the
    # number of independent workgroups up.
    if cdiv(m, 256) * cdiv(n, 128) < 2 * num_cu:
        return NvFp4GemmConfig(
            group_tile_m=128 if m > 320 else 64,
            stage_k=32 if m > 320 else 64,
            waves_per_group_m=2,
            traversal_group_m=4,
            left_in_registers=False,
        )
    # Avoid an extra 128 padded rows at a tile boundary unless M is
    # large enough to amortize them.
    tall = m >= 1024 or (m >= 192 and cdiv(m, 256) * 2 == cdiv(m, 128))
    tile_m = 256 if tall else 128
    return NvFp4GemmConfig(
        group_tile_m=tile_m,
        group_tile_n=64 if not tall and k > 8192 else 128,
        stage_k=64 if tile_m == 256 else 32,
        waves_per_group_m=4 if tile_m == 256 else 2,
        k_unroll=1 if tile_m == 256 else 2,
        traversal_group_m=4,
        left_in_registers=False,
    )

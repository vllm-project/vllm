# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, replace
from functools import lru_cache

from vllm.utils.math_utils import cdiv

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
    b_lds_mode: str = "padding"

    @property
    def group_threads(self) -> int:
        return 32 * self.waves_per_group_m * self.waves_per_group_n

    @property
    def block_m(self) -> int:
        return self.group_tile_m * self.wave_groups_m

    @property
    def block_n(self) -> int:
        return self.group_tile_n * self.wave_groups_n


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


@lru_cache(maxsize=512)
def select_config(m: int, n: int, k: int, num_cu: int) -> NvFp4GemmConfig | None:
    """Pick a tiled schedule, or decode once for narrow, long prefill."""
    if m >= 512 and n <= 8 * num_cu and k >= 2048:
        # Narrow GEMMs cannot reuse much A across columns. At long M,
        # avoiding repeated decode and the split-K reduction pays off.
        return None

    if (m <= 16 and n <= 32 * num_cu) or (m <= 64 and n <= 16 * num_cu):
        # A standard-width tile leaves too few workgroups at small M. Keep
        # narrow fragments in registers and use K splits to fill the GPU.
        config = NvFp4GemmConfig(
            group_tile_n=16,
            stage_k=128,
            waves_per_group_n=1,
            right_in_registers=True,
            b_lds_mode="baseline",
        )
        return _split_k(config, m, n, k, 8 * num_cu, 16)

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
        if n >= 256 * num_cu and k <= 8192:
            return NvFp4GemmConfig(
                group_tile_n=32,
                stage_k=128,
                waves_per_group_n=1,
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

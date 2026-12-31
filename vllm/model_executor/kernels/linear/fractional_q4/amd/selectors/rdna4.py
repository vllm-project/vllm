# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from ..rdna4.types import (
    GROUP,
    DecodeDotConfig,
    DecodeWmmaConfig,
    StagedConfig,
    StreamConfig,
    W4A16Config,
    WeightLdsConfig,
    segment_groups,
)


def pick_weight_lds(rows: int, n: int, k: int) -> WeightLdsConfig:
    """Select a zero-scratch, A-direct W4A8 tile for `(rows, n, k)` on R9700."""
    gn = 8 if k <= 8192 else 4
    # Only the 96- and 128-row buckets reach this helper before prefill.
    if rows <= 128:
        if n == 8704:
            return WeightLdsConfig(
                bm=rows, bn=144, waves_m=rows // 16, waves_n=3, group_n=4
            )
        if n == 6656:
            return WeightLdsConfig(bm=128, bn=112, waves_m=8, waves_n=2, group_n=4)
    # Large-M prefill (M > 128): high weight-reuse A-direct tiles.
    if rows >= 512 and n >= 16384:
        return WeightLdsConfig(
            bm=256,
            bn=128,
            waves_m=8,
            waves_n=2,
            k_stage=64,
            mode="iu8",
            group_n=gn,
            db_b=True,
        )
    return WeightLdsConfig(
        bm=128,
        bn=128,
        waves_m=8,
        waves_n=2,
        k_stage=64,
        mode="iu8",
        group_n=gn,
        db_b=False,
    )


_R9700_MEASURED_TILES = {
    (8704, 6656): {
        48: WeightLdsConfig(
            bm=32,
            bn=144,
            waves_m=2,
            waves_n=3,
            k_stage=64,
            mode="iu8",
            group_n=4,
            db_b=False,
            hint=0,
        ),
        64: WeightLdsConfig(
            bm=64,
            bn=128,
            waves_m=4,
            waves_n=2,
            k_stage=64,
            mode="iu8",
            group_n=8,
            db_b=False,
            hint=0,
        ),
        96: None,
        128: None,
        512: None,
        1024: None,
        2048: None,
    },
    (6656, 4096): {
        96: WeightLdsConfig(
            bm=96,
            bn=144,
            waves_m=6,
            waves_n=3,
            k_stage=128,
            mode="iu4",
            group_n=4,
            db_b=False,
            hint=0,
        ),
        128: WeightLdsConfig(
            bm=128,
            bn=128,
            waves_m=8,
            waves_n=2,
            k_stage=128,
            mode="iu8",
            group_n=8,
            db_b=False,
            hint=0,
        ),
        512: None,
        1024: WeightLdsConfig(
            bm=128,
            bn=128,
            waves_m=8,
            waves_n=2,
            k_stage=64,
            mode="iu8",
            group_n=8,
            db_b=False,
            hint=0,
        ),
        2048: WeightLdsConfig(
            bm=128,
            bn=128,
            waves_m=8,
            waves_n=2,
            k_stage=64,
            mode="iu8",
            group_n=4,
            db_b=False,
            hint=0,
        ),
    },
    (39936, 6656): {
        96: WeightLdsConfig(
            bm=96,
            bn=144,
            waves_m=6,
            waves_n=3,
            k_stage=128,
            mode="iu4",
            group_n=4,
            db_b=False,
            hint=0,
        ),
        128: WeightLdsConfig(
            bm=128,
            bn=128,
            waves_m=8,
            waves_n=2,
            k_stage=64,
            mode="iu8",
            group_n=8,
            db_b=False,
            hint=0,
        ),
        256: WeightLdsConfig(
            bm=128,
            bn=128,
            waves_m=8,
            waves_n=2,
            k_stage=64,
            mode="iu8",
            group_n=8,
            db_b=False,
            hint=0,
        ),
        512: WeightLdsConfig(
            bm=128,
            bn=128,
            waves_m=8,
            waves_n=2,
            k_stage=64,
            mode="iu8",
            group_n=4,
            db_b=False,
            hint=0,
        ),
        1024: WeightLdsConfig(
            bm=256,
            bn=128,
            waves_m=8,
            waves_n=2,
            k_stage=64,
            mode="iu8",
            group_n=8,
            db_b=True,
            hint=0,
        ),
        2048: WeightLdsConfig(
            bm=128,
            bn=128,
            waves_m=8,
            waves_n=2,
            k_stage=64,
            mode="iu8",
            group_n=8,
            db_b=False,
            hint=0,
        ),
    },
    (6656, 19968): {
        96: WeightLdsConfig(
            bm=96,
            bn=144,
            waves_m=6,
            waves_n=3,
            k_stage=128,
            mode="iu4",
            group_n=4,
            db_b=False,
            hint=0,
        ),
        512: WeightLdsConfig(
            bm=128,
            bn=128,
            waves_m=8,
            waves_n=2,
            k_stage=64,
            mode="iu8",
            group_n=4,
            db_b=False,
            hint=0,
        ),
        1024: WeightLdsConfig(
            bm=128,
            bn=128,
            waves_m=8,
            waves_n=2,
            k_stage=64,
            mode="iu8",
            group_n=8,
            db_b=False,
            hint=0,
        ),
        2048: WeightLdsConfig(
            bm=128,
            bn=128,
            waves_m=8,
            waves_n=2,
            k_stage=64,
            mode="iu8",
            group_n=4,
            db_b=False,
            hint=0,
        ),
    },
}
# TP2 sharded widths use the measured default tiles. QKV also lost at M=128.
_TP2_FIRST_K3_ROW = {
    (4352, 6656): 512,
    (6656, 2048): 128,
    (19968, 6656): 128,
    (6656, 9984): 128,
    (101024, 6656): 128,
}


def _r9700_measured_tile(rows: int, n: int, k: int) -> WeightLdsConfig | None:
    """Use cold-ring winners on measured decode rows and large prefill buckets."""
    tp2_minimum = _TP2_FIRST_K3_ROW.get((n, k))
    if tp2_minimum is not None:
        # The TP2 gate-up 1024-row band regressed in the cold silicon retest.
        if (n, k) == (19968, 6656) and 768 <= rows < 1536:
            return None
        return pick_weight_lds(rows, n, k) if rows >= tp2_minimum else None
    if rows >= 1536:
        bucket = 2048
    elif rows >= 768:
        bucket = 1024
    elif rows >= 512:
        bucket = 512
    else:
        bucket = rows
    tiles = _R9700_MEASURED_TILES.get((n, k), {})
    if bucket not in tiles:
        return None
    tile = tiles[bucket]
    if tile is None:
        return pick_weight_lds(bucket, n, k)
    return tile


def select_schedule(m: int, n: int, k: int, bits: int, *, arch: str, tp_size: int):
    if m < 1 or n < 1 or n % 32 or k < 1 or k % GROUP:
        return None
    if bits == 16 and k <= 33280:
        return W4A16Config()
    if bits != 8 or k > 32768:
        return None
    if arch != "gfx1201" or tp_size > 2:
        return _select(m, n, k)
    if m <= 2 and (n, k) == (6656, 19968):
        return DecodeDotConfig(rows=m)
    if 3 <= m <= 16:
        if (n, k) == (6656, 4096):
            return DecodeWmmaConfig(waves_n=4, stage_x=True, prefetch_depth=2)
        if (n, k) in {(6656, 19968), (8704, 6656)}:
            return DecodeWmmaConfig(waves_n=2)
    measured = (
        _r9700_measured_tile(m, n, k)
        if ((n, k) in _TP2_FIRST_K3_ROW) == (tp_size == 2)
        else None
    )
    if measured:
        return measured
    return _select(m, n, k)


def _select(rows: int, n: int, k: int):
    # Cold-ring winners reproduced in both gfx1201 measurement sessions.
    if (rows, n, k) == (32, 8704, 6656):
        return StagedConfig(
            tiles=8, rows=32, bands=1, wave_tiles=2, hint=0, double_buffer=False
        )
    if (rows, n, k) == (32, 6656, 4096):
        return StagedConfig(
            tiles=4, rows=32, bands=1, wave_tiles=2, hint=0, double_buffer=True
        )
    if (rows, n, k) == (32, 6656, 19968):
        return StagedConfig(
            tiles=8, rows=32, bands=1, wave_tiles=2, hint=0, double_buffer=False
        )
    if (rows, n, k) == (64, 8704, 6656):
        return StagedConfig(
            tiles=8, rows=32, bands=1, wave_tiles=2, hint=0, double_buffer=False
        )
    if (rows, n, k) == (64, 6656, 4096):
        return StagedConfig(
            tiles=8, rows=64, bands=2, wave_tiles=2, hint=1, double_buffer=True
        )
    if n == 202048 and k == 6656 and 64 <= rows <= 2048:
        return StagedConfig(
            tiles=8,
        )
    if rows > 16 and n % 64 == 0:
        return StagedConfig(
            tiles=8 if n % 128 == 0 else 4,
        )
    band = rows if rows <= 2 else 16
    # Small grids split K to fill the 128 SIMDs with several waves each.
    segments = k // GROUP // segment_groups(k // GROUP)
    return StreamConfig(rows=band, tiles=2, waves=segments if n <= 8704 else 1, hint=1)

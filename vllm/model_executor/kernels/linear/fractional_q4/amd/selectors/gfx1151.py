# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from ..rdna3.types import (
    DotConfig,
    Iu4Config,
    Iu4LdsConfig,
    Iu8ActivationConfig,
    Iu8KSplitConfig,
    Iu8WeightLdsConfig,
    PersistentPanelConfig,
    W4A16WmmaConfig,
    WmmaConfig,
)
from .drafter import pick_w4a16_config


def _bulk(*, waves_n: int, tiles_m: int = 1, w_hint: int = 2, lds_cap_kb: int = 0):
    # Keep 8 KiB per activation stage for both M16 and M32.
    return W4A16WmmaConfig(
        weight_load="bulk",
        stage_k=256 // tiles_m,
        tiles_m=tiles_m,
        waves_n=waves_n,
        w_hint=w_hint,
        lds_cap_kb=lds_cap_kb,
    )


_DRAFTER_64X128 = W4A16WmmaConfig(
    stage_k=64, waves_n=4, waves_m=2, tiles_m=2, tiles_n=2
)
DRAFTER_PINS = {
    (1, 6144, 6656): _bulk(waves_n=4),
    (1, 6656, 4096): _bulk(waves_n=7),
    (1, 6656, 19968): _bulk(waves_n=7, lds_cap_kb=32),
    (1, 6656, 33280): _bulk(waves_n=7, lds_cap_kb=32),
    (1, 10240, 6656): _bulk(waves_n=4, lds_cap_kb=32),
    (1, 39936, 6656): _bulk(waves_n=4, lds_cap_kb=32),
    (8, 6144, 6656): _bulk(waves_n=4),
    (8, 6656, 4096): _bulk(waves_n=7),
    (8, 6656, 19968): _bulk(waves_n=7, lds_cap_kb=32),
    (8, 6656, 33280): _bulk(waves_n=7),
    (8, 10240, 6656): _bulk(waves_n=8, w_hint=0),
    (8, 39936, 6656): _bulk(waves_n=4, lds_cap_kb=32),
    (12, 6144, 6656): _bulk(waves_n=4),
    (12, 6656, 4096): _bulk(waves_n=7, w_hint=0),
    (12, 6656, 19968): _bulk(waves_n=7, lds_cap_kb=32),
    (12, 6656, 33280): _bulk(waves_n=7),
    (12, 10240, 6656): _bulk(waves_n=4, lds_cap_kb=32),
    (12, 39936, 6656): _bulk(waves_n=4, lds_cap_kb=32),
    (16, 6144, 6656): _bulk(waves_n=4),
    (16, 6656, 4096): _bulk(waves_n=7, w_hint=0),
    (16, 6656, 19968): _bulk(waves_n=7, lds_cap_kb=32),
    (16, 6656, 33280): _bulk(waves_n=7, w_hint=0),
    (16, 10240, 6656): _bulk(waves_n=4, lds_cap_kb=32),
    (16, 39936, 6656): _bulk(waves_n=4, lds_cap_kb=32),
    (32, 6144, 6656): _bulk(tiles_m=2, waves_n=4),
    (32, 6656, 4096): _bulk(tiles_m=2, waves_n=4),
    (32, 6656, 33280): W4A16WmmaConfig(stage_k=128, tiles_m=2, waves_n=8),
    (32, 10240, 6656): _bulk(tiles_m=2, waves_n=8, w_hint=0),
    (32, 39936, 6656): _bulk(tiles_m=2, waves_n=4),
    (48, 10240, 6656): _DRAFTER_64X128,
    (64, 10240, 6656): _DRAFTER_64X128,
    (128, 39936, 6656): _DRAFTER_64X128,
}


def _bulk_iu8(*, tiles_m: int, waves_n: int, w_hint: int = 0, lds_cap_kb: int = 0):
    return Iu8ActivationConfig(
        tiles_m=tiles_m,
        waves_n=waves_n,
        stage_x=True,
        weight_load="bulk",
        w_hint=w_hint,
        lds_cap_kb=lds_cap_kb,
    )


_STRIX_K2_WINNERS = {
    (8704, 6656, 16): _bulk_iu8(tiles_m=1, waves_n=4),
    (6656, 4096, 16): _bulk_iu8(tiles_m=1, waves_n=4),
    (39936, 6656, 1): _bulk_iu8(tiles_m=1, waves_n=4, lds_cap_kb=48),
    (39936, 6656, 16): _bulk_iu8(tiles_m=1, waves_n=4, lds_cap_kb=48),
    (39936, 6656, 32): _bulk_iu8(tiles_m=2, waves_n=8, lds_cap_kb=48),
    (202048, 6656, 1): _bulk_iu8(tiles_m=1, waves_n=8, lds_cap_kb=48),
    (202048, 6656, 16): _bulk_iu8(tiles_m=1, waves_n=8, w_hint=2, lds_cap_kb=48),
    (202048, 6656, 32): _bulk_iu8(tiles_m=2, waves_n=8, lds_cap_kb=48),
}

# Inclusive M bounds. The last tile also handles larger prefill batches.
_TILES = {
    (8704, 6656): (
        (32, Iu8KSplitConfig(tiles_m=2, tiles_n=1, waves_m=1, waves_n=2, k_stage=64)),
        (48, Iu8KSplitConfig(tiles_m=3, tiles_n=2, waves_m=1, waves_n=2, k_stage=64)),
        (
            64,
            Iu8KSplitConfig(
                tiles_m=4, tiles_n=1, waves_m=1, waves_n=4, k_stage=64, w_hint=2
            ),
        ),
        (96, Iu8KSplitConfig(tiles_m=3, tiles_n=2, waves_m=1, waves_n=4, split_k=4)),
        (128, Iu8KSplitConfig(tiles_m=4, tiles_n=1, waves_m=1, waves_n=2, k_stage=64)),
        (160, Iu8KSplitConfig(tiles_m=5, tiles_n=1, waves_m=1, waves_n=8)),
        (192, Iu8KSplitConfig(tiles_m=3, tiles_n=2, waves_m=2, waves_n=4, k_stage=64)),
        (256, Iu8KSplitConfig(tiles_m=4, tiles_n=1, waves_m=1, waves_n=4)),
        (320, Iu8KSplitConfig(tiles_m=5, tiles_n=1, waves_m=1, waves_n=8)),
        (384, Iu8KSplitConfig(tiles_m=3, tiles_n=2, waves_m=2, waves_n=4, k_stage=64)),
        (511, Iu8KSplitConfig(tiles_m=4, tiles_n=1, waves_m=1, waves_n=4)),
        (
            512,
            Iu8WeightLdsConfig(
                bm=128,
                bn=64,
                waves_m=2,
                waves_n=2,
                k_stage=128,
                group_n=8,
                single_segment=True,
            ),
        ),
        (
            2048,
            Iu8KSplitConfig(
                tiles_m=4, tiles_n=2, waves_m=2, waves_n=4, single_segment=True
            ),
        ),
    ),
    (6656, 4096): (
        (32, Iu8KSplitConfig(tiles_m=2, tiles_n=1, waves_m=1, waves_n=2, k_stage=64)),
        (48, Iu8KSplitConfig(tiles_m=3, tiles_n=2, waves_m=1, waves_n=2, k_stage=64)),
        (64, Iu8KSplitConfig(tiles_m=2, tiles_n=1, waves_m=2, waves_n=2, k_stage=64)),
        (96, Iu8KSplitConfig(tiles_m=3, tiles_n=2, waves_m=2, waves_n=4, k_stage=64)),
        (
            128,
            Iu8KSplitConfig(
                tiles_m=4, tiles_n=1, waves_m=1, waves_n=4, k_stage=64, w_hint=2
            ),
        ),
        (160, Iu8KSplitConfig(tiles_m=5, tiles_n=1, waves_m=1, waves_n=8)),
        (320, Iu8KSplitConfig(tiles_m=4, tiles_n=1, waves_m=1, waves_n=4)),
        (384, Iu8KSplitConfig(tiles_m=4, tiles_n=1, waves_m=2, waves_n=4)),
        (511, Iu8KSplitConfig(tiles_m=4, tiles_n=1, waves_m=1, waves_n=4)),
        (
            512,
            Iu8KSplitConfig(
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=2,
                k_stage=64,
                single_segment=True,
            ),
        ),
        (
            2048,
            Iu8KSplitConfig(
                tiles_m=4, tiles_n=2, waves_m=2, waves_n=4, single_segment=True
            ),
        ),
    ),
    (6656, 19968): (
        (32, Iu8KSplitConfig(tiles_m=2, tiles_n=1, waves_m=1, waves_n=2, k_stage=64)),
        (48, Iu8KSplitConfig(tiles_m=3, tiles_n=2, waves_m=1, waves_n=2, k_stage=64)),
        (64, Iu8KSplitConfig(tiles_m=2, tiles_n=1, waves_m=2, waves_n=2, k_stage=64)),
        (96, Iu8KSplitConfig(tiles_m=3, tiles_n=2, waves_m=1, waves_n=4, split_k=4)),
        (128, Iu8KSplitConfig(tiles_m=4, tiles_n=2, waves_m=2, waves_n=4, split_k=4)),
        (160, Iu8KSplitConfig(tiles_m=5, tiles_n=1, waves_m=1, waves_n=8)),
        (320, Iu8KSplitConfig(tiles_m=4, tiles_n=1, waves_m=1, waves_n=4)),
        (384, Iu8KSplitConfig(tiles_m=4, tiles_n=1, waves_m=2, waves_n=4)),
        (511, Iu8KSplitConfig(tiles_m=4, tiles_n=1, waves_m=1, waves_n=4)),
        (
            512,
            Iu8KSplitConfig(
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                w_hint=2,
                single_segment=True,
            ),
        ),
        (
            1024,
            Iu8KSplitConfig(
                tiles_m=4, tiles_n=2, waves_m=2, waves_n=4, single_segment=True
            ),
        ),
        (
            1377,
            Iu8KSplitConfig(
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=2,
                k_stage=64,
                single_segment=True,
            ),
        ),
        (
            2048,
            Iu8KSplitConfig(
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                w_hint=2,
                single_segment=True,
            ),
        ),
    ),
    (202048, 6656): (
        (48, Iu8KSplitConfig(tiles_m=3, tiles_n=2, waves_m=1, waves_n=2, k_stage=64)),
        (64, Iu8KSplitConfig(tiles_m=4, tiles_n=2, waves_m=1, waves_n=4, k_stage=64)),
        (96, Iu8KSplitConfig(tiles_m=3, tiles_n=2, waves_m=2, waves_n=4, k_stage=64)),
        (128, Iu8KSplitConfig(tiles_m=4, tiles_n=2, waves_m=2, waves_n=4)),
        (160, Iu8KSplitConfig(tiles_m=5, tiles_n=1, waves_m=1, waves_n=8)),
        (192, Iu8KSplitConfig(tiles_m=3, tiles_n=2, waves_m=2, waves_n=4, k_stage=64)),
        (256, Iu8KSplitConfig(tiles_m=4, tiles_n=2, waves_m=2, waves_n=4, k_stage=64)),
        (320, Iu8KSplitConfig(tiles_m=5, tiles_n=1, waves_m=1, waves_n=8)),
        (384, Iu8KSplitConfig(tiles_m=4, tiles_n=2, waves_m=2, waves_n=4, k_stage=64)),
        (511, Iu8KSplitConfig(tiles_m=7, tiles_n=1, waves_m=1, waves_n=8)),
        (2048, Iu8KSplitConfig(tiles_m=4, tiles_n=2, waves_m=2, waves_n=4)),
    ),
}


def select_schedule(m: int, n: int, k: int, bits: int):
    if m <= 0 or n <= 0 or k <= 0 or n % 32 or k % 256 or bits not in (8, 16):
        return None
    split = 1 if n > 16384 else 4
    if bits == 16:
        if (tile := DRAFTER_PINS.get((m, n, k))) is not None:
            return tile
        if m <= 32:
            return pick_w4a16_config(m, n, k)
        if m <= 64 and (n, k) == (39936, 6656):
            return WmmaConfig(tiles_m=4, split=1, waves_n=8, stage_k=32, bits=16)
        if m >= 512:
            if (n, k) == (6144, 6656):
                return WmmaConfig(
                    tiles_m=2,
                    split=4,
                    waves_n=1 if m < 1024 else 2,
                    stage_k=32,
                    bits=16,
                )
            if n == 6656 and (k == 4096 or (m < 1024 and k in (19968, 33280))):
                return WmmaConfig(tiles_m=2, split=4, waves_n=2, stage_k=32, bits=16)
    else:
        if (m, n, k) in ((1, 6656, 4096), (1, 8704, 6656), (16, 6656, 19968)):
            return PersistentPanelConfig(
                waves_n=4, persistent_wgs=80, w_hint=2, lds_cap_kb=48
            )
        if m <= 32:
            row = 16 if n == 202048 and 2 <= m < 16 else m
            if (tile := _STRIX_K2_WINNERS.get((n, k, row))) is not None:
                return tile
        if m >= 32 and (entries := _TILES.get((n, k))):
            for bound, tile in entries:
                if m <= bound:
                    return tile
            return entries[-1][1]
        if m <= 4:
            return DotConfig(rows=1 if m == 1 else 4, split=split)
        if m <= 8 and (n, k) == (39936, 6656):
            return DotConfig(rows=8, split=split)
        if 8 < m < 16 and (n, k) == (6656, 4096):
            return DotConfig(rows=16, split=split)
        if (n, k) == (39936, 6656):
            if m == 64:
                return Iu4LdsConfig(bm=64, bn=128, waves_m=2, waves_n=4)
            if m == 128:
                return Iu4LdsConfig(
                    bm=32,
                    bn=128,
                    waves_m=2,
                    waves_n=4,
                    both_planes=True,
                    group_n=4,
                    w_hint=2,
                )
            if m >= 512:
                return Iu4Config(
                    packed_metadata=True, tiles_m=4, waves_n=4, lead=1, extra_smem=32768
                )
        if m >= 512 and k >= 1024:
            return Iu4Config(packed_metadata=True, tiles_m=3, waves_n=8, lead=2)
    tiles = 1 if m <= 16 or m == 32 else 2 if m <= 128 else 4
    waves = 1 if m in (32, 64) else (4 if m <= 16 else 8) // split
    return WmmaConfig(tiles_m=tiles, split=split, waves_n=waves, stage_k=64, bits=bits)

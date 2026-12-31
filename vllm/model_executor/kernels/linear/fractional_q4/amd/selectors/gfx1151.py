# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from ..rdna3.types import (
    DotConfig,
    DrafterM32Config,
    DrafterMidMConfig,
    Gfx11V3AbIu4Config,
    Gfx11V3StreamConfig,
    Iu8KSplitConfig,
    PrefetchActivationLdsConfig,
    PrefillConfig,
    PrefillWeightLdsConfig,
    StrixDrafterM16Config,
    StrixDrafterM32Config,
    WmmaConfig,
)
from .drafter import pick_w4a16_config

DRAFTER_PINS = {
    (1, 6144, 6656): StrixDrafterM16Config(waves_n=4, w_hint=2, lds_cap_kb=0),
    (1, 6656, 4096): StrixDrafterM16Config(waves_n=7, w_hint=2, lds_cap_kb=16),
    (1, 6656, 19968): StrixDrafterM16Config(waves_n=7, w_hint=2, lds_cap_kb=32),
    (1, 6656, 33280): StrixDrafterM16Config(waves_n=7, w_hint=2, lds_cap_kb=32),
    (1, 10240, 6656): StrixDrafterM16Config(waves_n=4, w_hint=2, lds_cap_kb=32),
    (1, 39936, 6656): StrixDrafterM16Config(waves_n=4, w_hint=2, lds_cap_kb=32),
    (8, 6144, 6656): StrixDrafterM16Config(waves_n=4, w_hint=2, lds_cap_kb=16),
    (8, 6656, 4096): StrixDrafterM16Config(waves_n=7, w_hint=2, lds_cap_kb=16),
    (8, 6656, 19968): StrixDrafterM16Config(waves_n=7, w_hint=2, lds_cap_kb=32),
    (8, 6656, 33280): StrixDrafterM16Config(waves_n=7, w_hint=2, lds_cap_kb=0),
    (8, 10240, 6656): StrixDrafterM16Config(waves_n=8, w_hint=0, lds_cap_kb=16),
    (8, 39936, 6656): StrixDrafterM16Config(waves_n=4, w_hint=2, lds_cap_kb=32),
    (12, 6144, 6656): StrixDrafterM16Config(waves_n=4, w_hint=2, lds_cap_kb=16),
    (12, 6656, 4096): StrixDrafterM16Config(waves_n=7, w_hint=0, lds_cap_kb=16),
    (12, 6656, 19968): StrixDrafterM16Config(waves_n=7, w_hint=2, lds_cap_kb=32),
    (12, 6656, 33280): StrixDrafterM16Config(waves_n=7, w_hint=2, lds_cap_kb=16),
    (12, 10240, 6656): StrixDrafterM16Config(waves_n=4, w_hint=2, lds_cap_kb=32),
    (12, 39936, 6656): StrixDrafterM16Config(waves_n=4, w_hint=2, lds_cap_kb=32),
    (16, 6144, 6656): StrixDrafterM16Config(waves_n=4, w_hint=2, lds_cap_kb=0),
    (16, 6656, 4096): StrixDrafterM16Config(waves_n=7, w_hint=0, lds_cap_kb=0),
    (16, 6656, 19968): StrixDrafterM16Config(waves_n=7, w_hint=2, lds_cap_kb=32),
    (16, 6656, 33280): StrixDrafterM16Config(waves_n=7, w_hint=0, lds_cap_kb=0),
    (16, 10240, 6656): StrixDrafterM16Config(waves_n=4, w_hint=2, lds_cap_kb=32),
    (16, 39936, 6656): StrixDrafterM16Config(waves_n=4, w_hint=2, lds_cap_kb=32),
    (32, 6144, 6656): StrixDrafterM32Config(waves_n=4, w_hint=2, lds_cap_kb=0),
    (32, 6656, 4096): StrixDrafterM32Config(waves_n=4, w_hint=2, lds_cap_kb=0),
    (32, 10240, 6656): StrixDrafterM32Config(waves_n=8, w_hint=0, lds_cap_kb=0),
    (32, 39936, 6656): StrixDrafterM32Config(waves_n=4, w_hint=2, lds_cap_kb=0),
}


_STRIX_K2_WINNERS = {
    (8704, 6656, 16): PrefetchActivationLdsConfig(
        tiles_m=1,
        waves_n=4,
        w_hint=0,
        lds_cap_kb=0,
    ),
    (6656, 4096, 16): PrefetchActivationLdsConfig(
        tiles_m=1,
        waves_n=4,
        w_hint=0,
        lds_cap_kb=0,
    ),
    (39936, 6656, 1): PrefetchActivationLdsConfig(
        tiles_m=1,
        waves_n=4,
        w_hint=0,
        lds_cap_kb=48,
    ),
    (39936, 6656, 16): PrefetchActivationLdsConfig(
        tiles_m=1,
        waves_n=4,
        w_hint=0,
        lds_cap_kb=48,
    ),
    (39936, 6656, 32): PrefetchActivationLdsConfig(
        tiles_m=2,
        waves_n=8,
        w_hint=0,
        lds_cap_kb=48,
    ),
    (202048, 6656, 1): PrefetchActivationLdsConfig(
        tiles_m=1,
        waves_n=8,
        w_hint=0,
        lds_cap_kb=48,
    ),
    (202048, 6656, 16): PrefetchActivationLdsConfig(
        tiles_m=1,
        waves_n=8,
        w_hint=2,
        lds_cap_kb=48,
    ),
    (202048, 6656, 32): PrefetchActivationLdsConfig(
        tiles_m=2,
        waves_n=8,
        w_hint=0,
        lds_cap_kb=48,
    ),
}

_STRIX_LM_HEAD_M16_ROWS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
_TILES = {
    (8704, 6656): (
        (
            32,
            Iu8KSplitConfig(
                tiles_m=2,
                tiles_n=1,
                waves_m=1,
                waves_n=2,
                k_stage=64,
            ),
        ),
        (
            48,
            Iu8KSplitConfig(
                tiles_m=3,
                tiles_n=2,
                waves_m=1,
                waves_n=2,
                k_stage=64,
            ),
        ),
        (
            64,
            Iu8KSplitConfig(
                tiles_m=4,
                tiles_n=1,
                waves_m=1,
                waves_n=4,
                k_stage=64,
                split_k=1,
                group_n=8,
                w_hint=2,
            ),
        ),
        (
            96,
            Iu8KSplitConfig(
                tiles_m=3,
                tiles_n=2,
                waves_m=1,
                waves_n=4,
                k_stage=128,
                split_k=4,
            ),
        ),
        (
            128,
            Iu8KSplitConfig(
                tiles_m=4,
                tiles_n=1,
                waves_m=1,
                waves_n=2,
                k_stage=64,
            ),
        ),
        (
            160,
            Iu8KSplitConfig(tiles_m=5, tiles_n=1, waves_m=1, waves_n=8),
        ),
        (
            192,
            Iu8KSplitConfig(
                tiles_m=3,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                k_stage=64,
            ),
        ),
        (
            256,
            Iu8KSplitConfig(tiles_m=4, tiles_n=1, waves_m=1, waves_n=4),
        ),
        (
            320,
            Iu8KSplitConfig(tiles_m=5, tiles_n=1, waves_m=1, waves_n=8),
        ),
        (
            384,
            Iu8KSplitConfig(
                tiles_m=3,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                k_stage=64,
            ),
        ),
        (
            448,
            Iu8KSplitConfig(tiles_m=4, tiles_n=1, waves_m=1, waves_n=4),
        ),
        (
            512,
            PrefillWeightLdsConfig(
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=2,
                group_n=8,
                w_hint=0,
                k_stage=128,
            ),
        ),
        (
            1024,
            Iu8KSplitConfig(
                single_segment=True,
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                group_n=8,
                w_hint=0,
                k_stage=128,
            ),
        ),
        (
            1377,
            Iu8KSplitConfig(
                single_segment=True,
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                group_n=8,
                w_hint=0,
                k_stage=128,
            ),
        ),
        (
            2048,
            Iu8KSplitConfig(
                single_segment=True,
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                group_n=8,
                w_hint=0,
                k_stage=128,
            ),
        ),
    ),
    (6656, 4096): (
        (
            32,
            Iu8KSplitConfig(
                tiles_m=2,
                tiles_n=1,
                waves_m=1,
                waves_n=2,
                k_stage=64,
            ),
        ),
        (
            48,
            Iu8KSplitConfig(
                tiles_m=3,
                tiles_n=2,
                waves_m=1,
                waves_n=2,
                k_stage=64,
            ),
        ),
        (
            64,
            Iu8KSplitConfig(
                tiles_m=2,
                tiles_n=1,
                waves_m=2,
                waves_n=2,
                k_stage=64,
            ),
        ),
        (
            96,
            Iu8KSplitConfig(
                tiles_m=3,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                k_stage=64,
            ),
        ),
        (
            128,
            Iu8KSplitConfig(
                tiles_m=4,
                tiles_n=1,
                waves_m=1,
                waves_n=4,
                k_stage=64,
                split_k=1,
                group_n=8,
                w_hint=2,
            ),
        ),
        (
            160,
            Iu8KSplitConfig(tiles_m=5, tiles_n=1, waves_m=1, waves_n=8),
        ),
        (
            192,
            Iu8KSplitConfig(tiles_m=4, tiles_n=1, waves_m=1, waves_n=4),
        ),
        (
            256,
            Iu8KSplitConfig(tiles_m=4, tiles_n=1, waves_m=1, waves_n=4),
        ),
        (
            320,
            Iu8KSplitConfig(tiles_m=4, tiles_n=1, waves_m=1, waves_n=4),
        ),
        (
            384,
            Iu8KSplitConfig(tiles_m=4, tiles_n=1, waves_m=2, waves_n=4),
        ),
        (
            448,
            Iu8KSplitConfig(tiles_m=4, tiles_n=1, waves_m=1, waves_n=4),
        ),
        (
            512,
            Iu8KSplitConfig(
                single_segment=True,
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=2,
                group_n=8,
                w_hint=0,
                k_stage=64,
            ),
        ),
        (
            1024,
            Iu8KSplitConfig(
                single_segment=True,
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                group_n=8,
                w_hint=0,
                k_stage=128,
            ),
        ),
        (
            1377,
            Iu8KSplitConfig(
                single_segment=True,
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                group_n=8,
                w_hint=0,
                k_stage=128,
            ),
        ),
        (
            2048,
            Iu8KSplitConfig(
                single_segment=True,
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                group_n=8,
                w_hint=0,
                k_stage=128,
            ),
        ),
    ),
    (6656, 19968): (
        (
            32,
            Iu8KSplitConfig(
                tiles_m=2,
                tiles_n=1,
                waves_m=1,
                waves_n=2,
                k_stage=64,
            ),
        ),
        (
            48,
            Iu8KSplitConfig(
                tiles_m=3,
                tiles_n=2,
                waves_m=1,
                waves_n=2,
                k_stage=64,
            ),
        ),
        (
            64,
            Iu8KSplitConfig(
                tiles_m=2,
                tiles_n=1,
                waves_m=2,
                waves_n=2,
                k_stage=64,
            ),
        ),
        (
            96,
            Iu8KSplitConfig(
                tiles_m=3,
                tiles_n=2,
                waves_m=1,
                waves_n=4,
                k_stage=128,
                split_k=4,
            ),
        ),
        (
            128,
            Iu8KSplitConfig(
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                k_stage=128,
                split_k=4,
            ),
        ),
        (
            160,
            Iu8KSplitConfig(tiles_m=5, tiles_n=1, waves_m=1, waves_n=8),
        ),
        (
            192,
            Iu8KSplitConfig(tiles_m=4, tiles_n=1, waves_m=1, waves_n=4),
        ),
        (
            256,
            Iu8KSplitConfig(tiles_m=4, tiles_n=1, waves_m=1, waves_n=4),
        ),
        (
            320,
            Iu8KSplitConfig(tiles_m=4, tiles_n=1, waves_m=1, waves_n=4),
        ),
        (
            384,
            Iu8KSplitConfig(tiles_m=4, tiles_n=1, waves_m=2, waves_n=4),
        ),
        (
            448,
            Iu8KSplitConfig(tiles_m=4, tiles_n=1, waves_m=1, waves_n=4),
        ),
        (
            512,
            Iu8KSplitConfig(
                single_segment=True,
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                group_n=8,
                w_hint=2,
                k_stage=128,
            ),
        ),
        (
            1024,
            Iu8KSplitConfig(
                single_segment=True,
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                group_n=8,
                w_hint=0,
                k_stage=128,
            ),
        ),
        (
            1377,
            Iu8KSplitConfig(
                single_segment=True,
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=2,
                group_n=8,
                w_hint=0,
                k_stage=64,
            ),
        ),
        (
            2048,
            Iu8KSplitConfig(
                single_segment=True,
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                group_n=8,
                w_hint=2,
                k_stage=128,
            ),
        ),
    ),
    (202048, 6656): (
        (
            48,
            Iu8KSplitConfig(
                tiles_m=3,
                tiles_n=2,
                waves_m=1,
                waves_n=2,
                k_stage=64,
            ),
        ),
        (
            64,
            Iu8KSplitConfig(
                tiles_m=4,
                tiles_n=2,
                waves_m=1,
                waves_n=4,
                k_stage=64,
            ),
        ),
        (
            96,
            Iu8KSplitConfig(
                tiles_m=3,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                k_stage=64,
            ),
        ),
        (
            128,
            Iu8KSplitConfig(tiles_m=4, tiles_n=2, waves_m=2, waves_n=4),
        ),
        (
            160,
            Iu8KSplitConfig(tiles_m=5, tiles_n=1, waves_m=1, waves_n=8),
        ),
        (
            192,
            Iu8KSplitConfig(
                tiles_m=3,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                k_stage=64,
            ),
        ),
        (
            256,
            Iu8KSplitConfig(
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                k_stage=64,
            ),
        ),
        (
            320,
            Iu8KSplitConfig(tiles_m=5, tiles_n=1, waves_m=1, waves_n=8),
        ),
        (
            384,
            Iu8KSplitConfig(
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                k_stage=64,
            ),
        ),
        (
            448,
            Iu8KSplitConfig(tiles_m=7, tiles_n=1, waves_m=1, waves_n=8),
        ),
        (
            512,
            Iu8KSplitConfig(
                single_segment=True,
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                group_n=8,
                w_hint=0,
                k_stage=128,
            ),
        ),
        (
            1024,
            Iu8KSplitConfig(
                single_segment=True,
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                group_n=8,
                w_hint=0,
                k_stage=128,
            ),
        ),
        (
            1377,
            Iu8KSplitConfig(
                single_segment=True,
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                group_n=8,
                w_hint=0,
                k_stage=128,
            ),
        ),
        (
            2048,
            Iu8KSplitConfig(
                single_segment=True,
                tiles_m=4,
                tiles_n=2,
                waves_m=2,
                waves_n=4,
                group_n=8,
                w_hint=0,
                k_stage=128,
            ),
        ),
    ),
}


def select_schedule(m: int, n: int, k: int, bits: int):
    if m <= 0 or n <= 0 or k <= 0 or n % 32 or k % 256 or bits not in (8, 16):
        return None
    split = 1 if n > 16384 else 4
    if bits == 16:
        if (m, n, k) == (32, 6656, 33280):
            return DrafterM32Config(waves_n=8)
        if (m, n, k) in ((48, 10240, 6656), (128, 39936, 6656)):
            return DrafterMidMConfig(waves_n=4, waves_m=2, tm=2, tn=2)
        if (m, n, k) == (64, 10240, 6656):
            return DrafterMidMConfig(waves_n=4, waves_m=2, tm=2, tn=2, lds_cap_kb=48)
        if (tile := DRAFTER_PINS.get((m, n, k))) is not None:
            return tile
        if m <= 32:
            return pick_w4a16_config(m, n, k)
        if m <= 64 and (n, k) == (39936, 6656):
            return WmmaConfig(tiles_m=4, split=1, waves_n=8, stage_k=32, bits=16)
        if m >= 512 and k >= 1024:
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
    if bits == 8:
        if (m, n, k) in ((1, 6656, 4096), (1, 8704, 6656), (16, 6656, 19968)):
            return Gfx11V3StreamConfig(
                waves_n=4, persistent_wgs=80, w_hint=2, lds_cap_kb=48
            )
        if m >= 32 and (n, k) in _TILES and not (n == 202048 and m == 32):
            # The last bridge tile also covers the partial rows before prefill.
            rows = min(m, 448) if m < 512 else min(m, 2048)
            return next(cfg for bound, cfg in _TILES[n, k] if rows <= bound)
        row = 16 if n == 202048 and m in _STRIX_LM_HEAD_M16_ROWS else m
        if (tile := _STRIX_K2_WINNERS.get((n, k, row))) is not None:
            return tile
        if m <= 4:
            return DotConfig(rows=1 if m == 1 else 4, split=split)
        if m <= 8 and (n, k) == (39936, 6656):
            return DotConfig(rows=8, split=split)
        if 8 < m <= 16 and (n, k) == (6656, 4096):
            return DotConfig(rows=16, split=split)
        if (n, k) == (39936, 6656):
            if m == 64:
                return Gfx11V3AbIu4Config(bm=64, bn=128, waves_m=2, waves_n=4)
            if m == 128:
                return Gfx11V3AbIu4Config(
                    bm=32,
                    bn=128,
                    waves_m=2,
                    waves_n=4,
                    both_planes=True,
                    group_n=4,
                    w_hint=2,
                )
            if m >= 512:
                return PrefillConfig(
                    tiles_m=4, waves_n=4, lead=1, single_segment=True, extra_smem=32768
                )
        if m >= 512 and k >= 1024:
            return PrefillConfig(tiles_m=3, waves_n=8, lead=2)
    tiles = 1 if m <= 16 or m == 32 else 2 if m <= 128 else 4
    waves = 1 if m in (32, 64) else (4 if m <= 16 else 8) // split
    return WmmaConfig(tiles_m=tiles, split=split, waves_n=waves, stage_k=64, bits=bits)

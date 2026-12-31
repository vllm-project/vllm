# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from ..rdna3.types import (
    DotConfig,
    DrafterM16Config,
    DrafterM32Config,
    DrafterMidMConfig,
    Gfx11V3AbIu4Config,
    Gfx11V3StreamConfig,
    Iu8KSplitConfig,
    PrefetchActivationLdsConfig,
    PrefillConfig,
    WmmaConfig,
    XtxIu4Config,
    XtxRegSplitConfig,
    XtxUnpackedLdsConfig,
)
from .drafter import pick_w4a16_config

_GFX1100_DRAFTER_W4A16_V3_PINS = {
    (6144, 6656): (
        (1, 4, DrafterM16Config(waves_n=8, depth=2, w_hint=0)),
        (8, 8, DrafterM16Config(waves_n=8, depth=3, w_hint=1)),
        (15, 15, DrafterM16Config(waves_n=8, depth=2, w_hint=0)),
        (16, 16, DrafterM16Config(waves_n=8, depth=3, w_hint=1)),
    ),
    (6656, 2048): (
        (4, 4, DrafterM16Config(waves_n=4, depth=2, w_hint=0)),
        (8, 15, DrafterM16Config(waves_n=4)),
        (16, 16, DrafterM16Config(waves_n=4, depth=2, w_hint=0)),
    ),
    (10240, 6656): (
        (8, 15, DrafterM16Config(waves_n=8, depth=2, w_hint=0)),
        (16, 16, DrafterM16Config(waves_n=7, depth=2, w_hint=0)),
        (32, 32, DrafterM32Config(waves_n=4)),
    ),
    (19968, 6656): (
        (1, 4, DrafterM16Config(waves_n=4)),
        (8, 8, DrafterM16Config(waves_n=4, depth=2, w_hint=0)),
        (15, 16, DrafterM16Config(waves_n=4)),
        (
            48,
            48,
            DrafterMidMConfig(waves_n=4, waves_m=2, tm=2, tn=1, depth=2, w_hint=0),
        ),
    ),
    (39936, 6656): (
        (1, 1, DrafterM16Config(waves_n=4)),
        (4, 16, DrafterM16Config(waves_n=8, depth=2, w_hint=0)),
        (32, 32, DrafterM32Config(waves_n=8)),
    ),
}


def pick_gfx1100_drafter_w4a16_v3(m, n, k):
    for lo, hi, tile in _GFX1100_DRAFTER_W4A16_V3_PINS.get((n, k), ()):
        if lo <= m <= hi:
            return tile
    return None


_PINNED_W4 = {
    (6656, 4096): (
        (5, 32, XtxRegSplitConfig(split=4, tiles_m=1, waves_n=2, w_hint=0)),
        (
            65,
            255,
            XtxUnpackedLdsConfig(
                bm=64, bn=32, waves_m=2, waves_n=2, k_stage=64, group_n=2, w_hint=0
            ),
        ),
        (
            256,
            511,
            XtxIu4Config(
                tiles_m=2,
                waves_m=1,
                tiles_n=2,
                waves_n=4,
                band_rows=256,
                lead=1,
                w_hint=0,
            ),
        ),
        (
            512,
            1023,
            XtxIu4Config(
                tiles_m=4,
                waves_m=1,
                tiles_n=2,
                waves_n=4,
                band_rows=256,
                lead=1,
                w_hint=0,
            ),
        ),
        (
            1024,
            2048,
            XtxIu4Config(
                tiles_m=4,
                waves_m=1,
                tiles_n=2,
                waves_n=4,
                band_rows=256,
                lead=2,
                w_hint=0,
            ),
        ),
    ),
    (6656, 19968): (
        (5, 32, XtxRegSplitConfig(split=4, tiles_m=1, waves_n=2, w_hint=0)),
        (
            65,
            255,
            XtxUnpackedLdsConfig(
                bm=64, bn=32, waves_m=2, waves_n=2, k_stage=64, group_n=2, w_hint=0
            ),
        ),
        (
            512,
            1023,
            XtxIu4Config(
                tiles_m=4,
                waves_m=1,
                tiles_n=2,
                waves_n=4,
                band_rows=256,
                lead=2,
                w_hint=0,
            ),
        ),
        (
            1024,
            2048,
            XtxUnpackedLdsConfig(
                bm=128, bn=128, waves_m=4, waves_n=4, k_stage=64, group_n=4, w_hint=0
            ),
        ),
    ),
    (8704, 6656): (
        (5, 32, XtxRegSplitConfig(split=4, tiles_m=1, waves_n=2, w_hint=0)),
        (
            33,
            64,
            XtxUnpackedLdsConfig(
                bm=64, bn=64, waves_m=2, waves_n=4, k_stage=64, group_n=2, w_hint=0
            ),
        ),
        (
            65,
            255,
            XtxUnpackedLdsConfig(
                bm=128, bn=64, waves_m=4, waves_n=4, k_stage=128, group_n=4, w_hint=0
            ),
        ),
        (
            256,
            1023,
            XtxIu4Config(
                tiles_m=4,
                waves_m=1,
                tiles_n=2,
                waves_n=4,
                band_rows=256,
                lead=1,
                w_hint=0,
            ),
        ),
        (
            1024,
            2048,
            XtxIu4Config(
                tiles_m=4,
                waves_m=1,
                tiles_n=2,
                waves_n=4,
                band_rows=256,
                lead=2,
                w_hint=0,
            ),
        ),
    ),
    (39936, 6656): (
        (
            5,
            16,
            PrefetchActivationLdsConfig(rolling=True, tiles_m=1, waves_n=8, w_hint=0),
        ),
        (17, 32, XtxRegSplitConfig(split=4, tiles_m=1, waves_n=2, w_hint=0)),
        (
            33,
            64,
            XtxUnpackedLdsConfig(
                bm=64, bn=128, waves_m=2, waves_n=4, k_stage=64, group_n=2, w_hint=0
            ),
        ),
        (
            65,
            255,
            XtxUnpackedLdsConfig(
                bm=128, bn=128, waves_m=4, waves_n=4, k_stage=64, group_n=4, w_hint=0
            ),
        ),
        (
            256,
            511,
            XtxIu4Config(
                tiles_m=4,
                waves_m=1,
                tiles_n=2,
                waves_n=4,
                band_rows=256,
                lead=1,
                w_hint=0,
            ),
        ),
        (
            512,
            2048,
            XtxUnpackedLdsConfig(
                bm=128, bn=128, waves_m=4, waves_n=4, k_stage=64, group_n=4, w_hint=0
            ),
        ),
    ),
    (202048, 6656): (
        (
            5,
            16,
            PrefetchActivationLdsConfig(rolling=True, tiles_m=1, waves_n=8, w_hint=0),
        ),
        (
            17,
            32,
            PrefetchActivationLdsConfig(rolling=True, tiles_m=2, waves_n=8, w_hint=0),
        ),
        (
            33,
            64,
            XtxUnpackedLdsConfig(
                bm=64, bn=128, waves_m=2, waves_n=4, k_stage=64, group_n=2, w_hint=0
            ),
        ),
        (
            65,
            255,
            XtxUnpackedLdsConfig(
                bm=128, bn=128, waves_m=4, waves_n=4, k_stage=64, group_n=4, w_hint=0
            ),
        ),
    ),
    (2048, 6656): (
        (5, 16, XtxRegSplitConfig(split=4, tiles_m=1, waves_n=1, w_hint=0)),
        (17, 32, XtxRegSplitConfig(split=4, tiles_m=2, waves_n=1, w_hint=0)),
        (
            256,
            511,
            XtxIu4Config(
                tiles_m=3,
                waves_m=1,
                tiles_n=2,
                waves_n=4,
                band_rows=256,
                lead=2,
                w_hint=0,
            ),
        ),
        (
            512,
            1023,
            XtxIu4Config(
                tiles_m=4,
                waves_m=1,
                tiles_n=2,
                waves_n=4,
                band_rows=256,
                lead=2,
                w_hint=0,
            ),
        ),
        (
            1024,
            2048,
            XtxUnpackedLdsConfig(
                bm=128, bn=128, waves_m=4, waves_n=4, k_stage=64, group_n=4, w_hint=0
            ),
        ),
    ),
    (2304, 6656): (
        (5, 16, XtxRegSplitConfig(split=4, tiles_m=1, waves_n=1, w_hint=0)),
        (17, 32, XtxRegSplitConfig(split=4, tiles_m=2, waves_n=1, w_hint=0)),
        (
            256,
            1023,
            XtxIu4Config(
                tiles_m=2,
                waves_m=1,
                tiles_n=2,
                waves_n=4,
                band_rows=256,
                lead=2,
                w_hint=0,
            ),
        ),
        (
            1024,
            2048,
            XtxUnpackedLdsConfig(
                bm=128, bn=128, waves_m=4, waves_n=4, k_stage=64, group_n=4, w_hint=0
            ),
        ),
    ),
    (4352, 6656): (
        (5, 16, XtxRegSplitConfig(split=4, tiles_m=1, waves_n=1, w_hint=0)),
        (17, 32, XtxRegSplitConfig(split=4, tiles_m=1, waves_n=2, w_hint=0)),
        (
            65,
            511,
            XtxIu4Config(
                tiles_m=2,
                waves_m=1,
                tiles_n=2,
                waves_n=4,
                band_rows=256,
                lead=1,
                w_hint=0,
            ),
        ),
        (
            512,
            1023,
            XtxIu4Config(
                tiles_m=2,
                waves_m=1,
                tiles_n=2,
                waves_n=4,
                band_rows=256,
                lead=2,
                w_hint=0,
            ),
        ),
        (
            1024,
            2048,
            XtxIu4Config(
                tiles_m=4,
                waves_m=1,
                tiles_n=2,
                waves_n=4,
                band_rows=256,
                lead=2,
                w_hint=0,
            ),
        ),
    ),
    (6656, 2048): (
        (5, 32, XtxRegSplitConfig(split=4, tiles_m=1, waves_n=2, w_hint=0)),
        (
            33,
            64,
            XtxUnpackedLdsConfig(
                bm=64, bn=64, waves_m=2, waves_n=4, k_stage=64, group_n=2, w_hint=0
            ),
        ),
        (
            65,
            255,
            XtxUnpackedLdsConfig(
                bm=64, bn=32, waves_m=2, waves_n=2, k_stage=64, group_n=2, w_hint=0
            ),
        ),
        (
            512,
            1023,
            XtxIu4Config(
                tiles_m=3,
                waves_m=1,
                tiles_n=2,
                waves_n=4,
                band_rows=256,
                lead=2,
                w_hint=0,
            ),
        ),
        (
            1024,
            2048,
            XtxIu4Config(
                tiles_m=4,
                waves_m=1,
                tiles_n=2,
                waves_n=4,
                band_rows=256,
                lead=2,
                w_hint=0,
            ),
        ),
    ),
    (6656, 9984): (
        (5, 32, XtxRegSplitConfig(split=4, tiles_m=1, waves_n=2, w_hint=0)),
        (
            65,
            255,
            XtxUnpackedLdsConfig(
                bm=64, bn=32, waves_m=2, waves_n=2, k_stage=64, group_n=2, w_hint=0
            ),
        ),
        (
            256,
            511,
            XtxIu4Config(
                tiles_m=2,
                waves_m=1,
                tiles_n=2,
                waves_n=4,
                band_rows=256,
                lead=1,
                w_hint=0,
            ),
        ),
    ),
    (19968, 6656): (
        (
            5,
            16,
            PrefetchActivationLdsConfig(rolling=True, tiles_m=1, waves_n=8, w_hint=0),
        ),
        (17, 32, XtxRegSplitConfig(split=4, tiles_m=1, waves_n=2, w_hint=0)),
        (
            33,
            64,
            XtxUnpackedLdsConfig(
                bm=64, bn=128, waves_m=2, waves_n=4, k_stage=64, group_n=2, w_hint=0
            ),
        ),
        (
            65,
            255,
            XtxIu4Config(
                tiles_m=2,
                waves_m=1,
                tiles_n=2,
                waves_n=4,
                band_rows=256,
                lead=1,
                w_hint=0,
            ),
        ),
        (
            256,
            1023,
            XtxIu4Config(
                tiles_m=4,
                waves_m=1,
                tiles_n=2,
                waves_n=4,
                band_rows=256,
                lead=2,
                w_hint=0,
            ),
        ),
        (
            1024,
            2048,
            XtxUnpackedLdsConfig(
                bm=128, bn=128, waves_m=4, waves_n=4, k_stage=64, group_n=4, w_hint=0
            ),
        ),
    ),
    (101024, 6656): (
        (
            5,
            16,
            PrefetchActivationLdsConfig(rolling=True, tiles_m=1, waves_n=8, w_hint=0),
        ),
        (17, 32, XtxRegSplitConfig(split=4, tiles_m=2, waves_n=2, w_hint=0)),
        (
            33,
            255,
            XtxUnpackedLdsConfig(
                bm=64, bn=128, waves_m=2, waves_n=4, k_stage=64, group_n=2, w_hint=0
            ),
        ),
    ),
}


def pick_xtx_w4a8_v2(m: int, n: int, k: int):
    for first, last, config in _PINNED_W4.get((n, k), ()):
        if first <= m <= last:
            return config
    return None


def pick_xtx(m, n, k):
    if m == 16 and (n, k) in {(6656, 19968), (19968, 6656), (39936, 6656)}:
        return Gfx11V3StreamConfig(
            waves_n=4, persistent_wgs=192, w_hint=0, lds_cap_kb=0
        )
    if (m, n, k) in {(32, 39936, 6656), (128, 39936, 6656), (1024, 6656, 2048)}:
        return Gfx11V3AbIu4Config(
            bm=32, bn=128, waves_m=2, waves_n=4, both_planes=True, group_n=4, w_hint=2
        )
    if (m, n, k) == (32, 19968, 6656):
        return Gfx11V3AbIu4Config(bm=32, bn=128, waves_m=2, waves_n=4, both_planes=True)
    if (m, n, k) == (128, 4352, 6656):
        return Gfx11V3AbIu4Config(
            bm=64, bn=64, waves_m=4, waves_n=2, both_planes=True, group_n=4, w_hint=2
        )
    if (
        (m, n, k) in {(256, 6656, 4096), (64, 19968, 6656)}
        or (n, k) == (8704, 6656)
        and 64 <= m <= 128
        or (n, k) == (6656, 2048)
        and 256 <= m <= 512
    ):
        return Gfx11V3AbIu4Config(bm=64, bn=64, waves_m=4, waves_n=2, both_planes=True)
    if (n, k) == (39936, 6656) and 4096 <= m <= 8192:
        return Gfx11V3AbIu4Config(bm=64, bn=128, waves_m=2, waves_n=4)
    if pinned := pick_xtx_w4a8_v2(m, n, k):
        return pinned
    if (n, k) == (6656, 19968) and 256 <= m < 512:
        return PrefillConfig(tiles_m=2, waves_n=4, lead=2)
    if m > 2048 and (tile := _LARGE_PREFILL.get((n, k))):
        return tile
    if m >= 512 and k >= 1024:
        return PrefillConfig(tiles_m=3, waves_n=8, lead=2)
    return None


_LARGE_PREFILL = {
    (8704, 6656): PrefillConfig(tiles_m=3, waves_n=4, lead=2),
    (6656, 4096): PrefillConfig(tiles_m=3, waves_n=4, lead=2),
    (39936, 6656): PrefillConfig(tiles_m=3, waves_n=8, lead=3),
    (6656, 19968): PrefillConfig(tiles_m=4, waves_n=4, lead=2),
}


def select_schedule(m: int, n: int, k: int, bits: int):
    if min(m, n, k) <= 0 or n % 32 or k % 256 or bits not in (8, 16):
        return None
    # Preserve the FP32 reduction order across row counts.
    split = 1 if n > 16384 else 4
    if bits == 16:
        if pinned := pick_gfx1100_drafter_w4a16_v3(m, n, k):
            return pinned
        if m <= 32:
            return pick_w4a16_config(m, n, k)
    if bits == 8 and m <= 4:
        return DotConfig(rows=1 if m == 1 else 4, split=split)
    if (
        bits == 8
        and m in (32, 64)
        and (n, k) in {(6656, 19968), (8704, 6656), (6656, 4096), (202048, 6656)}
    ):
        if m == 32 and (n, k) == (6656, 4096):
            return XtxRegSplitConfig(split=4, tiles_m=2, waves_n=1, w_hint=0)
        return Iu8KSplitConfig(
            tiles_m=m // 16,
            tiles_n=1,
            waves_m=1,
            waves_n=4,
            k_stage=128,
            split_k=split,
            w_depth=4,
        )
    if bits == 8 and (pinned := pick_xtx(m, n, k)):
        return pinned
    if m in (32, 64):
        return WmmaConfig(tiles_m=m // 32, split=split, waves_n=1, bits=bits)
    tiles_m = 1 if m <= 16 else 2 if m <= 128 else 4
    return WmmaConfig(
        tiles_m=tiles_m, split=split, waves_n=(4 if m <= 16 else 8) // split, bits=bits
    )

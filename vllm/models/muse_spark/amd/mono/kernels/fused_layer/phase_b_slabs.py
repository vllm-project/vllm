# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
# ruff: noqa: E501
"""QKV weight slab layout (`repack_w`) and health records of phase B."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import range_constexpr

from vllm.models.muse_spark.amd.mono.kernels.dev import memrealtime

from .phase_b import CM_DEV, HLT_WORDS, QKG, TG, TILE, TPG, VT0, K, N, _rs


def _record(hlt_a, bid, cur, target, which):
    """Health record: (1, cur, target, bid, time, which) at HLT[8 + 8 bid], sticky HLT[0] = 1."""
    h_rs = _rs(hlt_a, HLT_WORDS * 4)
    at = fx.Int32(memrealtime() & 0x7FFFFFFF)
    rec = [
        fx.Int32(1),
        cur,
        target,
        fx.Int32(bid),
        at,
        fx.Int32(which),
        fx.Int32(0),
        fx.Int32(0),
    ]
    for h in range_constexpr(2):
        bo.buffer_store(
            fx.Vector.from_elements(rec[4 * h : 4 * h + 4], fx.Int32),
            h_rs,
            fx.Int32(8 + 8 * fx.Int32(bid) + 4 * h),
            cache_modifier=CM_DEV,
        )
    bo.buffer_store(fx.Int32(1), h_rs, fx.Int32(0), cache_modifier=CM_DEV)


SLAB_ORDERS = ("gdense", "kdense", "xil")


def tile_of(g, w):
    """The group -> tile table: qk groups g < QKG: waves 0..7 = tiles 8 g + w, wave 8 = tile VT0 + g;
    vo groups: tiles 9 g + w."""
    if g < QKG:
        return 8 * g + w if w < 8 else VT0 + g
    return 9 * g + w


def slab_pos(layout, g, kr, w):
    if layout == "gdense":
        return (g * 16 + kr) * TPG + w
    if layout == "kdense":
        return ((kr % 8) * 2 + kr // 8) * (TG * TPG) + g * TPG + w
    if layout == "xil":
        return ((kr * 2 + g % 2) * TPG + w) * 8 + g // 2
    raise ValueError(layout)


def repack_w(W, kr=16, layout="tiled"):
    """`[N, K]` row-major -> wlayout "tiled": `[tile][kr][16 rows][K / kr]` (each (tile, K-range) slab 16 KB contiguous);
    "swz": the same slabs, slab (tile, kr) stored at position kr ^ (tile % kr) inside its tile, so that the slabs one
    XCD reads (kr = x, x + 8) do not share the address bits 14..17 across tiles."""
    import torch

    ks = K // kr
    t = (
        W.view(N // TILE, TILE, kr, ks).permute(0, 2, 1, 3).contiguous()
    )  # [tile][kr][16][ks]
    if layout in SLAB_ORDERS:
        assert kr == 16
        src, dst = [], []
        for g in range(TG):
            for k in range(kr):
                for w in range(TPG):
                    src.append(tile_of(g, w) * kr + k)
                    dst.append(slab_pos(layout, g, k, w))
        assert sorted(dst) == list(range(N // TILE * kr))
        out = torch.empty_like(t).view(-1, TILE, ks)
        out[torch.tensor(dst, device=W.device)] = t.view(-1, TILE, ks)[
            torch.tensor(src, device=W.device)
        ]
        return out.view(N, K)
    if layout == "swz":
        nt = N // TILE
        idx = torch.arange(kr, device=W.device)[None, :] ^ (
            torch.arange(nt, device=W.device)[:, None] % kr
        )
        out = torch.empty_like(t)
        out.scatter_(1, idx[:, :, None, None].expand(nt, kr, TILE, ks), t)
        t = out
    return t.view(N, K)

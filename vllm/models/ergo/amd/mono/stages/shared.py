# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The TP-sharded shared expert: `up` (this rank's 1024 rows, K 8192 in two
halves) -> bf16, relu2 in fp32 -> bf16 HS, then `down` (8192 rows, K 1024)
-> bf16 partial -> every rank's AR2. Its output norm runs after the
all-reduce (`boundary.stage_ffn_boundary`). With TP-sharded routed experts
(TPX) the HS columns go to every rank's HSX instead, and the down projection
runs on this rank's hidden rows (`tpx.stage_shared_down`)."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import WAVES, row_sum
from vllm.models.ergo.amd.mono.common import copies as CP
from vllm.models.ergo.amd.mono.ops import (
    CM_DEV,
    CM_SYS,
    bf16_pair,
    bf16_round,
    mfma_bf16,
    rsrc,
    traced,
)
from vllm.models.ergo.amd.mono.stages import allreduce as AR
from vllm.models.ergo.amd.mono.stages import gemv

H, ROWS = L.HIDDEN, L.ROWS
UP_PARTS = 2
UP_K = H // UP_PARTS
DOWN_TASKS = H // ROWS  # 512
UP_CTAS = 128  # CTAs 128 .. 255


def up_groups(tp: int = L.TP) -> int:
    return L.si(tp) // ROWS  # 64 (TP8), 128 (TP4)


def up_loads(c, cta_idx):
    """Prefetch the first K half for this shared-up CTA (TP8: (rg, h) = (cta/2, cta%2);
    TP4: (rg, h=0) = (cta, 0), second half loaded in `stage_up`)."""
    if fx.const_expr(up_groups(c["tp"]) == UP_CTAS):
        rg, h = cta_idx, 0
    else:
        rg, h = cta_idx // UP_PARTS, cta_idx % UP_PARTS
    return _wloads(c, "w_su", c["si"], rg * ROWS, UP_K, ldk=H, k0=h * UP_K)


@traced
def stage_up(c, cta_idx, ops):
    """Shared up on x (XBUF) -> relu2 -> bf16 HS, then HSF rg.
    TP8 (64 groups on 128 CTAs): K split 2 via SPART.
    TP4 (128 groups on 128 CTAs): each CTA computes both K halves sequentially
    with half 1 prefetched before half 0's MFMAs and no SPART hand-off."""
    s, tid, lane, wave, red, si = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["si"],
    )
    if fx.const_expr(up_groups(c["tp"]) == UP_CTAS):
        rg = cta_idx
        ops1 = _wloads(c, "w_su", si, rg * ROWS, UP_K, ldk=H, k0=UP_K)
        ops = _bf(c, "w_su", ops)
        accs0 = gemv.mfmas_global_tiles(lane, wave, c["xbuf"], H, 0, UP_K, s, ops)
        ops1 = _bf(c, "w_su", ops1)
        accs1 = gemv.mfmas_global_tiles(lane, wave, c["xbuf"], H, UP_K, UP_K, s, ops1)
        for tm in range_constexpr(len(accs0)):
            acc = fx.Vector.from_elements(
                [accs0[tm][d] + accs1[tm][d] for d in range(4)], fx.Float32
            )
            fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
            gpu.barrier()
            t_cnt = min(L.TILE_M, s - tm * L.TILE_M)
            if tid < (ROWS // 2) * t_cnt:
                rp, ti = tid % (ROWS // 2), tid // (ROWS // 2)
                t = tm * L.TILE_M + ti
                vs = []
                for d in range_constexpr(2):
                    v = bf16_round(row_sum(red, 2 * rp + d, ti))
                    v = fx.max(v, fx.Float32(0.0))
                    vs.append(v * v)
                _store_hs(c, t, rg * ROWS + 2 * rp, vs)
            gpu.barrier()
        if const_expr(not c["tpx"]):
            CP.publish(c, "hsf", rg)
        gpu.barrier()
        return
    rg, h = cta_idx // UP_PARTS, cta_idx % UP_PARTS
    ops = _bf(c, "w_su", ops)
    accs = gemv.mfmas_global_tiles(lane, wave, c["xbuf"], H, h * UP_K, UP_K, s, ops)
    for tm in range_constexpr(len(accs)):
        fx.ptr_store(accs[tm], red + (wave * 64 + lane) * 4)
        gpu.barrier()
        t_cnt = min(L.TILE_M, s - tm * L.TILE_M)
        if h > 0:  # noqa: SIM102
            if tid < ROWS * t_cnt:
                r, ti = tid % ROWS, tid // ROWS
                t = tm * L.TILE_M + ti
                c["put"](c["spart"], (rg * s + t) * ROWS + r, row_sum(red, r, ti))
        if h == 0:  # noqa: SIM102
            if tid < (ROWS // 2) * t_cnt:
                rp, ti = tid % (ROWS // 2), tid // (ROWS // 2)
                t = tm * L.TILE_M + ti
                got = c["poll"](
                    [
                        (c["spart"], (rg * s + t) * ROWS + 2 * rp + d, 1)
                        for d in range(2)
                    ]
                )
                vs = []
                for d in range_constexpr(2):
                    v = bf16_round(
                        row_sum(red, 2 * rp + d, ti) + got[d][0].bitcast(fx.Float32)
                    )
                    v = fx.max(v, fx.Float32(0.0))
                    vs.append(v * v)
                _store_hs(c, t, rg * ROWS + 2 * rp, vs)
        gpu.barrier()
    if const_expr(not c["tpx"]):  # noqa: SIM102
        if h == 0:
            CP.publish(c, "hsf", rg)
    gpu.barrier()


def _store_hs(c, t, col, vs):
    """HS columns col, col + 1 of token t: this rank's HS, or (TPX) every
    rank's HSX at this rank's columns, the pair's sign bits clear (ReLU² >= 0;
    a NaN's cleared) so a written word never reads as pending."""
    word = bf16_pair(vs[0], vs[1]).bitcast(fx.Int32)
    if const_expr(not c["tpx"]):
        bo.buffer_store(
            word, rsrc(c["hs"]), (t * c["si"] + col) // 2, cache_modifier=CM_DEV
        )
        return
    from vllm.models.ergo.amd.mono.stages import tpx as TX

    word = word & fx.Int32(0x7FFF7FFF)
    at = (t * L.SHARED_INTER + c["rank"] * c["si"] + col) // 2
    for r in TX._treg(c, "tshs"):
        bo.buffer_store(
            word, rsrc(r, c["S"] * L.SHARED_INTER * 2), at, cache_modifier=CM_SYS
        )


def pack_mxfp8(w):
    """(host) bf16 `[rows, K]` -> MXFP8 (vLLM's quantizer) in the uint8 layout
    `gemv.loads_mx` reads."""
    import torch

    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    m, k = w.shape
    codes, sc = mxfp8_e4m3_quantize(w.contiguous())
    perm = codes.view(torch.uint8).reshape(m, k // 128, 4, 4, 8).transpose(2, 3)
    return torch.cat([perm.reshape(-1), sc.view(torch.uint8).reshape(-1)])


def _wloads(c, name, rows, row0, k, ldk=None, k0=0):
    """`gemv.loads` of the shared weight `name` (`w_su`, `w_sd`); MXFP8-packed
    ones (`c["mx"]`, see `pack_mxfp8`) through `gemv.loads_mx`."""
    w = c["args"][name]
    if c["mx"][name]:
        return gemv.loads_mx(c["lane"], c["wave"], w, rows, row0, k, ldk=ldk, k0=k0)
    return gemv.loads(c["lane"], c["wave"], w, row0, k, ldk=ldk, k0=k0)


def _bf(c, name, ops):
    """`_wloads`' operands as bf16 (MXFP8 dequantized in registers)."""
    return gemv.deq_mx(ops) if c["mx"][name] else ops


def down_loads(c, rgd):
    return _wloads(c, "w_sd", H, rgd * ROWS, c["si"])


@traced
def wait_hs(c):
    if c["tid"] < up_groups(c["tp"]):
        c["poll"]([(CP.mine(c, "hsf"), c["tid"], 1)])
    gpu.barrier()


@traced
def stage_down_pair(c, rg0, rg1, dops):
    """Both shared-down row groups (rg0, rg1) on ONE read of HS -> bf16
    partials -> every rank's AR2 (dual red buffer at s <= 16)."""
    s, tid, lane, wave, red, si = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["si"],
    )
    nt = L.ntiles(s)
    per, n = gemv.chunks(si)
    g = lane // ROWS
    r_x = rsrc(c["hs"])
    dops = [_bf(c, "w_sd", dops[0]), _bf(c, "w_sd", dops[1])]
    accs = [[fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)] for _ in range(nt)]
    for i in range_constexpr(per):
        kk = fx.min(wave + WAVES * i, n - 1) * gemv.KCH + g * 8
        for q in range_constexpr(4):
            w0 = dops[0][i][q].bitcast(fx.BFloat16)
            w1 = dops[1][i][q].bitcast(fx.BFloat16)
            for tm in range_constexpr(nt):
                t = fx.min(tm * L.TILE_M + lane % ROWS, s - 1)
                xb = fx.Vector(
                    bo.buffer_load(
                        r_x,
                        (t * si + kk + 32 * q) // 2,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                if const_expr(gemv.const_live(per, n)):
                    live = wave + WAVES * i < n
                    xb = fx.Vector.from_elements(
                        [live.select(xb[d], fx.Int32(0)) for d in range(4)], fx.Int32
                    )
                xbf = xb.bitcast(fx.BFloat16)
                accs[tm][0] = mfma_bf16(w0, xbf, accs[tm][0])
                accs[tm][1] = mfma_bf16(w1, xbf, accs[tm][1])
    red_stride = WAVES * 64 * 4
    if const_expr(s <= L.TILE_M):
        fx.ptr_store(accs[0][0], red + (wave * 64 + lane) * 4)
        fx.ptr_store(accs[0][1], red + (red_stride + (wave * 64 + lane) * 4))
        gpu.barrier()
        half_thr = s * (ROWS // 2)
        if tid < 2 * half_thr:
            j = tid // half_thr
            rem = tid % half_thr
            i, rp = rem // (ROWS // 2), rem % (ROWS // 2)
            rgd = (j == 0).select(rg0, rg1)
            rptr = red + j * red_stride
            v0 = bf16_round(row_sum(rptr, 2 * rp, i))
            v1 = bf16_round(row_sum(rptr, 2 * rp + 1, i))
            AR.push(c, "ar2", i, rgd * ROWS + 2 * rp, [v0, v1])
        gpu.barrier()
        return
    for tm in range_constexpr(nt):
        t_cnt = min(L.TILE_M, s - tm * L.TILE_M)
        for j, rgd in ((0, rg0), (1, rg1)):
            fx.ptr_store(accs[tm][j], red + (wave * 64 + lane) * 4)
            gpu.barrier()
            if tid < t_cnt * (ROWS // 2):
                i, rp = tid // (ROWS // 2), tid % (ROWS // 2)
                v0 = bf16_round(row_sum(red, 2 * rp, i))
                v1 = bf16_round(row_sum(red, 2 * rp + 1, i))
                AR.push(c, "ar2", tm * L.TILE_M + i, rgd * ROWS + 2 * rp, [v0, v1])
            gpu.barrier()


@traced
def stage_down(c, rgd, ops):
    """Down rows 16 rgd .. on HS -> bf16 partials -> every rank's AR2."""
    s, tid, lane, wave, red, si = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["si"],
    )
    ops = _bf(c, "w_sd", ops)
    accs = gemv.mfmas_global_tiles(lane, wave, c["hs"], si, 0, si, s, ops)
    for tm in range_constexpr(len(accs)):
        fx.ptr_store(accs[tm], red + (wave * 64 + lane) * 4)
        gpu.barrier()
        t_cnt = min(L.TILE_M, s - tm * L.TILE_M)
        if tid < t_cnt * (ROWS // 2):
            i, rp = tid // (ROWS // 2), tid % (ROWS // 2)
            v0 = bf16_round(row_sum(red, 2 * rp, i))
            v1 = bf16_round(row_sum(red, 2 * rp + 1, i))
            AR.push(c, "ar2", tm * L.TILE_M + i, rgd * ROWS + 2 * rp, [v0, v1])
        gpu.barrier()

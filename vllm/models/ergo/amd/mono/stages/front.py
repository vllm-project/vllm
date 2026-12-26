# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The next layer's attention front at the end of the launch: its wqkv GEMV on
`out` (bf16, fp32 accumulation, K split 4, on the front tasks), then a task a
(head, token group): the per-head q / k RMSNorm and, on sliding-window layers, the
interleaved RoPE, in fp32 with `ops/attention.py`'s roundings -> `q_out`,
`k_out`, `v_out`, the next attention's inputs, and k / v into its paged KV
cache (`kv` != 0) in place of the attention's own cache update.

    gemv   (CTAs F0 .. N0 - 1): 32 qkv rows x a quarter of K (the token rows
           read once for both row groups) -> fp32 partials (FPART)
    heads  (CTAs N0 ..): a wave a token, two elements a lane (an interleaved
           RoPE pair): the K parts added in order and rounded to bf16 (the
           GEMM's output), the norm and RoPE -> the outputs
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import BLOCKS, WAVES, row_sum
from vllm.models.ergo.amd.mono.common import copies as CP
from vllm.models.ergo.amd.mono.common import gfx942 as G942
from vllm.models.ergo.amd.mono.common.arch import GFX942
from vllm.models.ergo.amd.mono.ops import (
    CM_DEV,
    bf16_pair,
    bf16_round,
    hw_rsq,
    ld,
    mfma_bf16,
    rsrc,
    st,
    traced,
    wave_sum,
    xshfl,
)
from vllm.models.ergo.amd.mono.stages import gemv
from vllm.models.ergo.amd.mono.stages.boundary import fp8x2

H, ROWS, D = L.HIDDEN, L.ROWS, L.HEAD_DIM
TASK_GROUPS = 2  # row groups a task: the token rows read once for both
PARTS = 4
PART_K = H // PARTS
GEMV_CTAS = 160  # CTAs F0 .. N0 - 1 (1 task/CTA at TP8, 2 at TP4)
F0 = L.NRED  # the GEMV tasks' CTAs: 64 .. 223
N0 = F0 + GEMV_CTAS  # the head tasks' CTAs: 224 .. (`head_groups`)
REARM_CTAS = 8  # CTAs at least past the heads (`experts.stage_inter_rearm`)


def qkv_rows(tp: int = L.TP) -> int:
    return L.qkv_rows(tp)


def heads(tp: int = L.TP) -> int:
    return L.qh(tp) + 2 * L.kvh(tp)


def tasks(tp: int = L.TP) -> int:
    return (qkv_rows(tp) // ROWS) // TASK_GROUPS * PARTS  # 160 (TP8), 320 (TP4)


def f32_of(w):
    return fx.Int32(w).bitcast(fx.Float32)


def _task(task):
    """(first row group, K part) of GEMV task `task`."""
    return task // PARTS * TASK_GROUPS, task % PARTS


def loads(c, task):
    """GEMV task (row groups g, g + 1, K part q): this wave's wqkv rows."""
    g, q = _task(task)
    return [
        gemv.loads(c["lane"], c["wave"], c["args"]["w_qkv"], (g + i) * ROWS, PART_K,
                   ldk=H, k0=q * PART_K, packed=c["packed"]["w_qkv"])
        for i in range(TASK_GROUPS)
    ]  # fmt: skip


@traced
def wait_out(c):
    """Every boundary task's OUTF: `out` is complete."""
    if c["tid"] < L.NRED:
        c["poll"]([(CP.mine(c, "outf"), c["tid"], 1)])
    gpu.barrier()


def _mfmas(lane, wave, x, k0, s, ops):
    """`gemv.mfmas_global` for every row group of `ops` across `nt` 16-token
    tiles on one read of the weights and one read of each token row for both
    row groups (bf16 `[s, H]` at `x`, columns k0 .. k0 + PART_K)."""
    nt = L.ntiles(s)
    per, n = gemv.chunks(PART_K)
    g = lane // ROWS
    r_x = rsrc(x)
    accs = [[fx.Vector.filled(4, 0.0, fx.Float32) for _ in ops] for _ in range(nt)]
    for i in range_constexpr(per):
        kk = fx.min(wave + WAVES * i, n - 1) * gemv.KCH + g * 8
        for q in range_constexpr(4):
            for tm in range_constexpr(nt):
                t = fx.min(tm * L.TILE_M + lane % ROWS, s - 1)
                xb = fx.Vector(
                    bo.buffer_load(r_x, (t * H + k0 + kk + 32 * q) // 2, vec_width=4,
                                   dtype=T.i32, cache_modifier=CM_DEV)
                )  # fmt: skip
                if const_expr(gemv.const_live(per, n)):
                    live = wave + WAVES * i < n
                    xb = fx.Vector.from_elements(
                        [live.select(xb[d], fx.Int32(0)) for d in range(4)], fx.Int32
                    )
                for j in range_constexpr(len(ops)):
                    accs[tm][j] = mfma_bf16(
                        ops[j][i][q].bitcast(fx.BFloat16),
                        xb.bitcast(fx.BFloat16),
                        accs[tm][j],
                    )
    return accs


@traced
def stage_gemv(c, task, ops):
    """GEMV task (g, q) on `out`'s K part q (device scope): fp32 partials of
    its 32 rows -> FPART `[token][row][part]`; the head tasks add the parts."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    qr = qkv_rows(c["tp"])
    g, q = _task(task)
    accs = _mfmas(lane, wave, c["args"]["out"], q * PART_K, s, ops)
    red_stride = WAVES * 64 * 4
    if const_expr(s <= L.TILE_M):
        fx.ptr_store(accs[0][0], red + (wave * 64 + lane) * 4)
        fx.ptr_store(accs[0][1], red + (red_stride + (wave * 64 + lane) * 4))
        gpu.barrier()
        half_thr = ROWS * s
        if tid < 2 * half_thr:
            j = tid // half_thr
            rem = tid % half_thr
            r, ti = rem % ROWS, rem // ROWS
            row = (g + j) * ROWS + r
            val = row_sum(red + j * red_stride, r, ti)
            c["put"](c["fpart"], (ti * qr + row) * PARTS + q, val)
        gpu.barrier()
        return
    for tm in range_constexpr(len(accs)):
        t_cnt = min(L.TILE_M, s - tm * L.TILE_M)
        for j in range_constexpr(TASK_GROUPS):
            fx.ptr_store(accs[tm][j], red + (wave * 64 + lane) * 4)
            gpu.barrier()
            if tid < ROWS * t_cnt:
                r, ti = tid % ROWS, tid // ROWS
                t = tm * L.TILE_M + ti
                row = (g + j) * ROWS + r
                c["put"](c["fpart"], (t * qr + row) * PARTS + q, row_sum(red, r, ti))
            gpu.barrier()


def head_groups(s: int, tp: int = L.TP) -> int:
    """Token groups the head tasks split a step into: one a token pass (WAVES
    tokens), as many as leave `REARM_CTAS` CTAs past the heads."""
    return max(1, min(-(-s // WAVES), (BLOCKS - REARM_CTAS - N0) // heads(tp)))


@traced
def stage_head(c, h, g, ng):
    """Head task h (q heads, then k heads, then v heads) over token group g of
    ng: tokens WAVES (g + ng p) + wave."""
    s, lane, wave, tp = c["S"], c["lane"], c["wave"], c["tp"]
    a = c["args"]
    qh, kvh, qr = L.qh(tp), L.kvh(tp), qkv_rows(tp)
    is_q = h < qh
    is_k = (h >= qh) & (h < qh + kvh)
    kv_h = is_k.select(h - qh, h - (qh + kvh))
    w = is_q.select(a["q_norm_w"], a["k_norm_w"])
    w0, w1 = (v for v in ld(w, 2 * lane, fx.Float32, 2))
    rope = fx.Int32(a["rope"]) != 0
    np_ = -(-s // (WAVES * ng))
    tts = [wave + WAVES * (g + ng * p) for p in range(np_)]
    # every pass's FPART-independent loads first (they return under the wait)
    pre = []
    for p in range_constexpr(np_):
        tc = fx.min(tts[p], s - 1)
        pos = ld(a["positions"], 2 * tc, fx.Int32)
        cs = ld(a["cos_sin"], pos * D + lane, fx.Float32)
        sn = ld(a["cos_sin"], pos * D + D // 2 + lane, fx.Float32)
        pre.append((cs, sn, ld(a["slot_mapping"], 2 * tc, fx.Int32)))
    scale = ld(is_k.select(a["k_scale"], a["v_scale"]), 0, fx.Float32)
    for p in range_constexpr(np_):
        t = tts[p]
        if t < s:
            # the K parts of elements 2 lane, 2 lane + 1, added in part order
            e0 = (t * qr + h * D + 2 * lane) * PARTS
            got = c["poll"]([(c["fpart"], e0 + 2 * i, 2) for i in range(PARTS)])
            parts = [f32_of(got[i // 2][i % 2]) for i in range(2 * PARTS)]
            x0, x1 = parts[0], parts[PARTS]
            for i in range_constexpr(1, PARTS):
                x0, x1 = x0 + parts[i], x1 + parts[PARTS + i]
            x0, x1 = bf16_round(x0), bf16_round(x1)
            r = hw_rsq(
                wave_sum(x0 * x0 + x1 * x1) * fx.Float32(1.0 / D) + fx.Float32(c["eps"])
            )
            n0, n1 = bf16_round(x0 * r * w0), bf16_round(x1 * r * w1)
            cs, sn, slot = pre[p]
            cs, sn = rope.select(cs, fx.Float32(1.0)), rope.select(sn, fx.Float32(0.0))
            y0, y1 = n0 * cs - n1 * sn, n1 * cs + n0 * sn
            # v: the GEMV's bf16 values as they are
            y0, y1 = (is_q | is_k).select(y0, x0), (is_q | is_k).select(y1, x1)
            pair = bf16_pair(y0, y1).bitcast(fx.Int32)
            if is_q:
                st(a["q_out"], ((t * qh + h) * D + 2 * lane) // 2, pair)
            if is_k:
                st(a["k_out"], ((t * kvh + kv_h) * D + 2 * lane) // 2, pair)
            if ~(is_q | is_k):
                st(a["v_out"], ((t * kvh + kv_h) * D + 2 * lane) // 2, pair)
            if ~is_q:
                _kv_insert(
                    c,
                    a,
                    is_k,
                    kv_h,
                    lane,
                    pair,
                    bf16_round(y0),
                    bf16_round(y1),
                    slot,
                    scale,
                )


@traced
def _kv_insert(c, a, is_k, kv_h, lane, pair, y0, y1, slot, scale):
    """K or v of a token into the next layer's paged cache at `slot` (`kv`: 0
    none, 1 bf16, 2 fp8 per-tensor `scale`), as `reshape_and_cache_flash`:
    `[blocks, kvh, block_size, 2 D]`; padding slots are negative."""
    kv = fx.Int32(a["kv"])
    kvh = L.kvh(c["tp"])
    bs = c["kv_bs"]
    if const_expr(kvh == 1):
        slot_idx = slot
    else:
        blk = slot // bs
        off = slot % bs
        slot_idx = (blk * kvh + kv_h) * bs + off
    # the slot's row base in 64 bits: a cache view can pass 4 GiB, past a
    # buffer store's 32-bit offset; the offset within the row stays 32-bit
    row = fx.Int64(slot_idx) * fx.Int64(2 * D)
    e = is_k.select(fx.Int32(0), fx.Int32(D)) + 2 * lane
    if (kv == 1) & (slot >= 0):
        st(fx.Int64(a["kv_cache"]) + row * 2, e // 2, pair)
    inv = fx.Float32(1.0) / scale
    if const_expr(GFX942):
        # vLLM's fp8 cache on gfx942 is e4m3fnuz (`current_platform.fp8_dtype`)
        code = G942.fp8x2_fnuz(y0 * inv, y1 * inv, G942.FNUZ_MAX)
    else:
        code = fp8x2(y0 * inv, y1 * inv, fx.Int32(127))
    word = code | (xshfl(code, 1) << 16)
    if (kv == 2) & (slot >= 0) & (lane % 2 == 0):
        st(fx.Int64(a["kv_cache"]) + row, e // 4, word)

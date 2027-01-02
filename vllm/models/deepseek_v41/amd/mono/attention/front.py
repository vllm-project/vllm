# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K1 `front`: one DeepSeek-V4.1 attention layer from its normed input row to
the rotated query and the step's KV rows in the sliding-window cache.

One launch a layer and rank, `BLOCKS` CTAs x `THREADS` threads, S rows.
Every CTA issues its weight loads (its wqkv part and its wq_b tasks) at the
kernel start, before it waits on anything; the stages:

    xq     (S > 16: S x 2 K halves, on the 32 CTAs without a wqkv part): the
           bf16 input's half -> vLLM's MXFP8 -> X8 (published, a flag each)
    kt     (S): the token's attention keys for K2 -- top-k compressed slots
           through the kv source's block table, then window slots -> KT
    wqkv_a (112 row tiles x 2 K halves, 16 rows): the input's MXFP8 half --
           quantized in the CTA (S <= 16) or X8's -- a token tile at a time
           (the next tile's rows in flight) times wqkv's -> fp32 partials ->
           QKVP
    qkv    (S): the halves summed -> bf16; q_norm -> bf16 -> MXFP8 -> QX8
           (published, a flag a token); kv_norm -> bf16 -> GPT-J RoPE -> bf16
           -> the fp8_ds_mla record at the token's slot
    wq_b   (H x 512 / 16, 16 rows): QX8 times wq_b -> bf16 -> GPT-J RoPE of
           each head's dims 448.. -> q (global, bf16)

Each elementwise step follows vLLM's ROCm path (`mxfp8_quantize`,
`FusedQKVRMSNorm`, `fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert`);
the GEMV reductions differ from the Triton GEMMs' only in their order.
Adapted from ATOM's V4.1 `attn_pre` (K1), less its mHC seam.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from ..common.grid import GRID_MAX
from .device import (
    BLOCKS,
    CM_DEV,
    FP8_MAX,
    THREADS,
    WAVES,
    Mailbox,
    bf16_round,
    bf_hi,
    bf_lo,
    butterfly,
    ceil_exp,
    clamp_fp8,
    div_rn,
    first_task,
    fp8_pack4,
    fresh,
    gstore,
    hw_rsq,
    ld_f32,
    ld_i32,
    mx_code,
    mx_mul,
    rsrc,
    stamp,
    tile_map,
    traced,
    uniform,
    xshfl,
)
from .gemv import (
    RED,
    gemv_loads,
    gemv_mfmas,
    lds_row,
    row_sum,
    rows_loads,
    rows_store,
    span_items,
)
from .plan import (
    COPIES,
    DATA,
    EPS,
    HALF,
    HEAD_DIM,
    HIDDEN,
    KEYS,
    KV_DIM,
    NOPE,
    PLAIN_ROW,
    Q_RANK,
    QKV_ROWS,
    ROPE,
    ROWS,
    TILE,
    TOPK,
    WINDOW,
    WQKV_KPARTS,
    WQKV_TASKS,
    Dims,
    cdiv,
    flag_copy,
    flag_stride,
    front_scratch,
    on_copy,
    tile_rows,
    token_tiles,
)

_STREAM = fx.Stream(None)
X_WORDS = HIDDEN // 4
X_GROUPS = HIDDEN // 32
QX_WORDS = Q_RANK // 4
KSTEPS = HIDDEN // 128 // WQKV_KPARTS  # a wqkv part's 128-steps
KWORDS = KSTEPS * 32
KGROUPS = KSTEPS * 4
XH = HIDDEN // WQKV_KPARTS  # a K half's values
XH_COLS = XH // 8 // 2  # 16 B items (8 values) a half of a K half
XH_RPR = THREADS // XH_COLS  # half-rows a round
XQ_ITEMS = XH // 8  # an xq unit's 16 B items (one a thread)
FRONT_POINTS = 6  # start, kt done, wqkv done, qkv done, wq_b done, (spare)


@dataclass(frozen=True, slots=True)
class FrontBuild:
    tokens: int
    tp: int
    ratio: int  # the layer's compress ratio (0: no top-k keys)
    timeline: bool = False
    swa_width: int = WINDOW  # the SWA index rows' width (the DSpark draft's: wider)
    tuned: bool = False
    # plain fp8 KV rows (`plan.PLAIN_ROW`) and fp8 q, instead of fp8_ds_mla
    # records and bf16 q
    plain_fp8_kv: bool = False


def plus(t0, v):
    return v if isinstance(t0, int) and t0 == 0 else v + t0


@traced
def publish(c, region, i, stride=0):
    """This CTA's stores visible device-wide, then the flag pair (region, i);
    a tuned build with `stride`: each of its copies (`back.publish`)."""
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if const_expr(c["tuned"] and stride):
        if c["tid"] < COPIES:
            c["mb"].put(region, c["tid"] * stride + i, fx.Int32(1))
    elif c["tid"] == 0:
        c["mb"].put(region, i, fx.Int32(1))


@traced
def publish_pairs(c, region, i, stride):
    """`publish` (every copy, `stride` apart) of data stored as mailbox pairs
    (their consumer polls every tag, `rows_poll`): the flag pairs with no
    wait on those stores, once every thread of the CTA issued its own. The
    last wave's threads put them (`stage_q_k1`'s stores none): a register
    their flag store reuses then waits on nothing of theirs."""
    gpu.barrier()
    j = c["tid"] - (THREADS - COPIES)
    if j >= 0:
        c["mb"].put(region, fx.max(j, 0) * stride + i, fx.Int32(1))


@traced
def await_flags(c, region, n, index):
    """Thread u < n polls flag `index(u)`; then the CTA proceeds."""
    tid = c["tid"]
    if tid < n:
        c["mb"].poll([(region, index(fx.min(tid, n - 1)), 1)])
    gpu.barrier()


def abs_bits(y):
    """|y|'s bit pattern (f32 `y`, an Int32): non-negative floats order as
    their bits, and a NaN's sort above every number's."""
    return y.bitcast(fx.Int32) & fx.Int32(0x7FFFFFFF)


def group_amax(ys, offs):
    """The NaN-propagating max of |y| over a 32-group (`ys` a thread's
    values, `offs` the xor lanes of the group's threads) as the integer max
    of the |y| bit patterns: the same value where no y is a NaN, a NaN
    (positive) iff one is. A scale code taken through `mx_code` /
    `moe.vllm_mx_code` is the same for every NaN: their first step, a
    NaN-propagating max with FLT_MIN, makes it the one canonical NaN."""
    m = abs_bits(ys[0])
    for y in ys[1:]:
        m = fx.max(m, abs_bits(y))
    for off in offs:
        m = fx.max(m, xshfl(m, off))
    return m.bitcast(fx.Float32)


def bf16_rne(y):
    """`bf16_round` in integer steps (`seam.bf16_round_int`): the bits of
    LLVM's fptrunc for every value that is not a NaN. The fptrunc turns every
    NaN into 0x7FC00000; this keeps a NaN's own high half. A product of bf16
    values and an rstd of their sums (IEEE-mode VALU) that is a NaN is a
    quiet one with a zero low half, so it stays that NaN: a NaN as under the
    fptrunc, of other bits."""
    b = y.bitcast(fx.Int32)
    return ((b + ((b >> 16) & 1) + fx.Int32(0x7FFF)) & fx.Int32(-65536)).bitcast(
        fx.Float32
    )


# ---------------------------------------------------------------- xq


def xq_loads(c, unit, pred):
    """(token, K half) `unit`'s bf16 input: its load only, 8 values a thread
    (threads past the half mirror its last item)."""
    a = c["args"]
    xr = rsrc(a["x"], pred.select(fx.Int64(0xFFFFFFFF), fx.Int64(0)))
    col = fx.min(c["tid"], XQ_ITEMS - 1)
    e = (unit >> 1) * a["x_stride"] + (unit & 1) * XH + col * 8
    return fx.Vector(bo.buffer_load(xr, e >> 1, vec_width=4, dtype=T.i32))


@traced
def stage_xq(c, unit, w, live):
    """`xq_loads`' values -> vLLM's MXFP8 -> X8 words / X8S codes of the
    unit (published by the caller)."""
    tid, lane = c["tid"], c["lane"]
    vals = []
    for d in range_constexpr(4):
        vals += [bf_lo(w[d]), bf_hi(w[d])]
    amax = abs(vals[0])
    for v in vals[1:]:
        amax = fx.max(amax, abs(v))
    amax = butterfly(amax, (1, 2), fx.max)
    code = mx_code(amax)
    mul = mx_mul(code)
    w0 = fp8_pack4(*[clamp_fp8(vals[q] * mul) for q in range(4)])
    w1 = fp8_pack4(*[clamp_fp8(vals[4 + q] * mul) for q in range(4)])
    t = unit >> 1
    part = unit & 1
    if live & (tid < XQ_ITEMS):
        bo.buffer_store(
            fx.Vector.from_elements([w0, w1], fx.Int32),
            rsrc(c["x8"]),
            t * X_WORDS + part * KWORDS + tid * 2,
            cache_modifier=CM_DEV,
        )
        if lane % 4 == 0:
            bo.buffer_store(
                code,
                rsrc(c["x8s"]),
                t * X_GROUPS + part * KGROUPS + (tid >> 2),
                cache_modifier=CM_DEV,
            )


# ---------------------------------------------------------------- kt


@traced
def stage_kt(c, t):
    """Token t's keys for K2: `KT[t][k] = slot | 1 << 31` for its top-k compressed
    rows (k < ntopk), the window slot for k in [ntopk, kv_len), -1 for an
    invalid or absent key; KLEN[t] = kv_len (0 for a pad row), KLEN[S + t] =
    ntopk."""
    tid = c["tid"]
    a, ratio = c["args"], c["ratio"]
    # device scope where this launch reads the table (K2's)
    cm = CM_DEV if const_expr(c.get("dev", False)) else 0
    slot = ld_i32(a["slot"], 2 * t)
    live = slot >= 0
    nswa = live.select(ld_i32(a["swa_lens"], t), fx.Int32(0))
    if const_expr(ratio > 0):
        pos = ld_i32(a["pos"], 2 * t)
        ntopk = live.select(fx.min((pos + 1) // ratio, fx.Int32(TOPK)), fx.Int32(0))
        req = ld_i32(a["t2r"], t)
    else:
        ntopk = fx.Int32(0)
    kv_len = ntopk + nswa
    for i in range_constexpr((KEYS + THREADS - 1) // THREADS):
        k = fresh(tid) + THREADS * i
        sidx = fx.min(fx.max(k - ntopk, 0), c["swa_width"] - 1)
        s_slot = ld_i32(a["swa_idx"], t * c["swa_width"] + sidx)
        val = (k < kv_len).select(s_slot, fx.Int32(-1))
        if const_expr(ratio > 0):
            local = ld_i32(a["topk"], t * TOPK + fx.min(k, TOPK - 1))
            lc = fx.max(local, 0)
            e = a["comp_block"]
            blk = ld_i32(a["comp_bt"], req * a["bt_stride"] + lc // e)
            c_slot = (blk * e + lc % e) | fx.Int32(-2147483648)
            c_val = (local >= 0).select(c_slot, fx.Int32(-1))
            val = (k < ntopk).select(c_val, val)
        if k < KEYS:
            bo.buffer_store(val, rsrc(a["kt"]), t * KEYS + k, cache_modifier=cm)
    if tid == 0:
        bo.buffer_store(kv_len, rsrc(a["klen"]), t, cache_modifier=cm)
        bo.buffer_store(ntopk, rsrc(a["klen"]), c["S"] + t, cache_modifier=cm)


# ---------------------------------------------------------------- wqkv_a


def x_half_loads(c, part, pred, t0, n):
    """Tokens t0 .. t0 + n's bf16 input, K half `part`: its loads only (16 B a
    lane-item, 8 values; a thread one column of [2 n half-rows, 160]), masked
    off on CTAs without a wqkv part."""
    a = c["args"]
    xr = rsrc(a["x"], pred.select(fx.Int64(0xFFFFFFFF), fx.Int64(0)))
    hr0, col = tile_map(c["tid"], XH_COLS)
    e0 = part * XH + col * 8
    out = []
    for i in range((2 * n + XH_RPR - 1) // XH_RPR):
        hr = fx.min(hr0 + XH_RPR * i, 2 * n - 1)
        e = (t0 + (hr >> 1)) * a["x_stride"] + (hr & 1) * (XH // 2) + e0
        out.append(fx.Vector(bo.buffer_load(xr, e >> 1, vec_width=4, dtype=T.i32)))
    return out


@traced
def quant_x_half(c, regs, n):
    """`x_half_loads`' values -> vLLM's MXFP8 rows of the K half in LDS (a
    32-group = 4 lanes)."""
    tid, lane = c["tid"], c["lane"]
    x_row, s_row = lds_row(KWORDS), lds_row(KGROUPS)
    hr0, col = tile_map(tid, XH_COLS)
    act = tid < XH_RPR * XH_COLS
    for i in range_constexpr(len(regs)):
        hr = hr0 + XH_RPR * i
        w = regs[i]
        vals = []
        for d in range_constexpr(4):
            vals += [bf_lo(w[d]), bf_hi(w[d])]
        amax = abs(vals[0])
        for v in vals[1:]:
            amax = fx.max(amax, abs(v))
        amax = butterfly(amax, (1, 2), fx.max)
        code = mx_code(amax)
        mul = mx_mul(code)
        w0 = fp8_pack4(*[clamp_fp8(vals[q] * mul) for q in range(4)])
        w1 = fp8_pack4(*[clamp_fp8(vals[4 + q] * mul) for q in range(4)])
        tok = hr >> 1
        half = hr & 1
        if act & (hr < 2 * n):
            fx.ptr_store(
                fx.Vector.from_elements([w0, w1], fx.Int32),
                c["xl"] + (tok * x_row + half * (KWORDS // 2) + col * 2),
            )
            if lane % 4 == 0:
                fx.ptr_store(
                    code, c["xsl"] + (tok * s_row + half * (KGROUPS // 2) + (col >> 2))
                )
    gpu.barrier()


# The split plan's wqkv weights in chunks of a step a wave (`wqkv_chunk`):
# a wave's next chunk issued once its last one landed (`run_front`)
WQKV_CHUNKS = -(-KSTEPS // WAVES)


def wqkv_chunk(c, task, part, j, live):
    """Chunk j of a wqkv part's weights (`gemv_loads`): steps WAVES j .. of K
    half `part`, one a wave (past a ragged chunk's last step a wave reads
    that step, as `gemv_loads` over the whole part does). The chunks'
    operands in order are that call's, step for step."""
    a = c["args"]
    return gemv_loads(
        c,
        a["wqkv"],
        a["wqkv_s"],
        HIDDEN,
        task * ROWS,
        kbeg=part * KSTEPS + WAVES * j,
        nsteps=min(WAVES, KSTEPS - WAVES * j),
        pred=live,
        vscale=True,
    )


@traced
def stage_wqkv(c, task, part, ops, t0, n, live, settle=False):
    """Rows 16 task .. of wqkv over K half `part` against tokens t0 .. t0 + n
    -> fp32 partials QKVP[part] (`live`: a CTA with a wqkv part; `settle`:
    `back.stage_woa`'s)."""
    tid, red = c["tid"], c["red"]
    gemv_mfmas(
        c,
        HIDDEN,
        c["xl"],
        c["xsl"],
        red,
        ops,
        rows=n,
        nsteps=KSTEPS,
        prefetch=c.get("split") is not None,
    )
    if const_expr(settle):
        rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if (tid < ROWS * n) & live:
        r = tid % ROWS
        tl = tid // ROWS
        t = plus(t0, tl)
        v = row_sum(red, r, tl)
        c["mb"].put(c["qkvp"], (part * c["S"] + t) * QKV_ROWS + task * ROWS + r, v)
    gpu.barrier()


# ---------------------------------------------------------------- q / kv norms


@traced
def stage_qkv(c, t):
    """Token t: the K halves summed -> bf16; q_norm -> bf16 -> MXFP8 (QX8);
    kv_norm -> bf16 -> RoPE -> bf16 -> the fp8_ds_mla record at
    slot_mapping[t] (plain: the fp8 row, `store_plain_row`). 256 threads (8 q
    columns and 2 kv columns each); threads 256.. mirror thread 255 and store
    nothing."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    a, s = c["args"], c["S"]
    tt = fx.min(tid, 255)
    mine = tid < 256
    qc = [fx.min(tt * 8 + j, Q_RANK - 1) for j in range(8)]
    # independent loads first: they overlap the partials' wait
    qw = [c["ldbf"](a["qn_w"], qc[j]) for j in range(8)]
    kw = [c["ldbf"](a["kvn_w"], tt * 2 + j) for j in range(2)]
    pos = ld_i32(a["pos"], 2 * t)
    slot = ld_i32(a["slot"], 2 * t)
    jr = tt - NOPE // 2
    is_rope = jr >= 0
    jj = fx.max(jr, 0)
    cs = is_rope.select(ld_f32(a["cos_sin"], pos * ROPE + jj), fx.Float32(1.0))
    sn = is_rope.select(ld_f32(a["cos_sin"], pos * ROPE + HALF + jj), fx.Float32(0.0))
    if const_expr(c["tuned"]):
        # the partials as 16 B (two-pair) loads: one poll batch, one round trip
        # (threads past the q columns read the last ones, their values unused)
        q0 = fx.min(tt * 8, Q_RANK - 8)
        specs = []
        for p in range_constexpr(2):
            r = (p * s + t) * QKV_ROWS
            specs += [(c["qkvp"], r + q0 + 2 * m, 2) for m in range(4)]
            specs += [(c["qkvp"], r + Q_RANK + tt * 2, 2)]
        got = [w for pair in c["mb"].poll(specs) for w in pair]  # [p][10 words]
        vals = [
            bf16_round(got[j].bitcast(fx.Float32) + got[10 + j].bitcast(fx.Float32))
            for j in range(10)
        ]
    else:
        specs = []
        for p in range_constexpr(2):
            specs += [(c["qkvp"], (p * s + t) * QKV_ROWS + qc[j], 1) for j in range(8)]
            specs += [
                (c["qkvp"], (p * s + t) * QKV_ROWS + Q_RANK + tt * 2 + j, 1)
                for j in range(2)
            ]
        got = c["mb"].poll(specs)
        vals = [
            bf16_round(
                got[j][0].bitcast(fx.Float32) + got[10 + j][0].bitcast(fx.Float32)
            )
            for j in range(10)
        ]
    xq = [((tt * 8 + j) < Q_RANK).select(vals[j], fx.Float32(0.0)) for j in range(8)]
    xk = vals[8:10]
    ssq = xq[0] * xq[0]
    for j in range_constexpr(1, 8):
        ssq = ssq + xq[j] * xq[j]
    ssq = butterfly(ssq, (32, 16, 8, 4, 2, 1))
    ssk = butterfly(xk[0] * xk[0] + xk[1] * xk[1], (32, 16, 8, 4, 2, 1))
    if (lane == 0) & mine:
        fx.ptr_store(ssq, red + wave)
        fx.ptr_store(ssk, red + 4 + wave)
    gpu.barrier()
    tq = (fx.ptr_load(red + 0) + fx.ptr_load(red + 1)) + (
        fx.ptr_load(red + 2) + fx.ptr_load(red + 3)
    )
    tk = (fx.ptr_load(red + 4) + fx.ptr_load(red + 5)) + (
        fx.ptr_load(red + 6) + fx.ptr_load(red + 7)
    )
    rq = hw_rsq(
        div_rn(tq, fx.Float32(float(Q_RANK)), fx.Float32(1.0 / Q_RANK))
        + fx.Float32(EPS)
    )
    rk = hw_rsq(
        div_rn(tk, fx.Float32(float(KV_DIM)), fx.Float32(1.0 / KV_DIM))
        + fx.Float32(EPS)
    )
    # q: bf16 normed row, then vLLM's MXFP8 (a 32-group = 4 threads)
    ys = [bf16_round((xq[j] * rq) * qw[j]) for j in range(8)]
    amax = abs(ys[0])
    for y in ys[1:]:
        amax = fx.max(amax, abs(y))
    code = mx_code(butterfly(amax, (1, 2), fx.max))
    mul = mx_mul(code)
    if const_expr(c.get("qx", False)):
        # 4 groups' E8M0 codes as one dword (QX8B), the scales of the indexer's
        # MXFP8 input
        word = butterfly(code << (((tt >> 2) & 3) * 8), (4, 8))
        if mine & (tt * 8 < Q_RANK) & ((tt & 15) == 0):
            bo.buffer_store(
                word,
                rsrc(c["qx8b"]),
                t * (Q_RANK // 128) + (tt >> 4),
                cache_modifier=CM_DEV,
            )
    if const_expr(c.get("index", False)):  # noqa: SIM102
        # the bf16 qr, vLLM's indexer's input
        if mine & (tt * 8 < Q_RANK):
            words = [
                fx.Vector.from_elements([ys[2 * i], ys[2 * i + 1]], fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)[0]
                for i in range(4)
            ]
            bo.buffer_store(
                fx.Vector.from_elements(words, fx.Int32),
                rsrc(a["qr_out"]),
                t * (Q_RANK // 2) + 4 * tt,
            )
    if mine & (tt * 8 < Q_RANK):
        w0 = fp8_pack4(*[clamp_fp8(ys[i] * mul) for i in range(4)])
        w1 = fp8_pack4(*[clamp_fp8(ys[4 + i] * mul) for i in range(4)])
        bo.buffer_store(
            fx.Vector.from_elements([w0, w1], fx.Int32),
            rsrc(c["qx8"]),
            t * QX_WORDS + 2 * tt,
            cache_modifier=CM_DEV,
        )
        if tt % 4 == 0:
            bo.buffer_store(
                code,
                rsrc(c["qx8s"]),
                t * (Q_RANK // 32) + tt // 4,
                cache_modifier=CM_DEV,
            )
    if const_expr(c["tuned"]):
        # QX8 is all wq_b waits on: its flags before the kv record (K2 reads
        # that, past the launch boundary), whose quant and stores follow
        publish(c, c["qrdy"], t, flag_stride(c["S"]))
    # kv: this thread's pair (2 tt, 2 tt + 1)
    kn = [bf16_round((xk[j] * rk) * kw[j]) for j in range(2)]
    if const_expr(c["plain_fp8_kv"]):
        store_plain_row(c, kn, cs, sn, slot, mine, tt)
    else:
        e0 = bf16_round(kn[0] * cs - kn[1] * sn)
        e1 = bf16_round(kn[0] * sn + kn[1] * cs)
        # record quant of the nope dims: a 64-block = 32 threads (half a wave).
        # On gfx942 FP8_MAX is 224: vLLM's gfx942 cache writer and reader use
        # FNUZ records with that maximum.
        amax = butterfly(fx.max(abs(e0), abs(e1)), (1, 2, 4, 8, 16), fx.max)
        rcode = ceil_exp(
            div_rn(
                fx.max(amax, fx.Float32(1e-4)),
                fx.Float32(FP8_MAX),
                fx.Float32(1.0 / FP8_MAX),
            )
        )
        inv = mx_mul(rcode)
        q0 = clamp_fp8(e0 * inv)
        q1 = clamp_fp8(e1 * inv)
        n0 = xshfl(q0, 1)
        n1 = xshfl(q1, 1)
        word = fp8_pack4(q0, q1, n0, n1)
        rope_word = (
            fx.Vector.from_elements([e0, e1], fx.Float32)
            .to(fx.BFloat16)
            .bitcast(fx.Int32)[0]
        )
        blk = a["swa_block"]
        sblock = slot // blk
        soff = slot % blk
        base = a["swa"] + fx.Int64(sblock) * fx.Int64(a["swa_stride"])
        rec = base + fx.Int64(soff * DATA)
        if mine & (tt % 32 == 0) & (tt < NOPE // 2):
            fx.ptr_store(rcode.bitcast(fx.Float32), red + 8 + tt // 32)
        gpu.barrier()
        if mine & (slot >= 0):
            if tt < NOPE // 2:
                if tt % 2 == 0:
                    gstore(rec + fx.Int64(2 * tt), word, words=1)
            else:
                gstore(rec + fx.Int64(NOPE + 4 * (tt - NOPE // 2)), rope_word, words=1)
            if tt == 0:
                sb = [fx.ptr_load(red + 8 + b).bitcast(fx.Int32) for b in range(7)]
                w0 = sb[0] | (sb[1] << 8) | (sb[2] << 16) | (sb[3] << 24)
                w1 = sb[4] | (sb[5] << 8) | (sb[6] << 16)
                sc = base + fx.Int64(blk * DATA + soff * 8)
                gstore(sc, fx.Vector.from_elements([w0, w1], fx.Int32), words=2)
    if const_expr(not c["tuned"]):
        publish(c, c["qrdy"], t)


@traced
def stage_q_k1(c, t):
    """`stage_qkv`'s q half alone (the split plan's, `run_front`): token t's
    q partials (both K halves) -> bf16 -> q_norm -> MXFP8 (QX8), QRDY in
    every copy. The same values as `stage_qkv`; its kv half runs on another
    CTA (`stage_kv_k1`), so this one polls the q pairs only and moves on to
    its wq_b task once QRDY is out. Waves 0 .. 3 poll (a thread q values
    8 tt .., `stage_qkv`'s sum of squares) and stage the values in LDS (`xl`:
    no wqkv part on this CTA); the norm and quantization run 4 values a
    thread on waves 0 .. 4 (8 threads a 32-group), half a wave's work."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    a, s = c["args"], c["S"]
    tt = fx.min(tid, 255)
    swave = uniform(wave)
    assert Q_RANK % 256 == 0
    qw = [c["ldbf"](a["qn_w"], fx.min(tid * 4 + e, Q_RANK - 1)) for e in range(4)]
    q0 = fx.min(tt * 8, Q_RANK - 8)
    specs = []
    for p in range_constexpr(2):
        r = (p * s + t) * QKV_ROWS
        specs += [(c["qkvp"], r + q0 + 2 * m, 2) for m in range(4)]
    # (a dynamic branch's body must not call a method of `c`)
    mbpoll, index = c["mb"].poll, c.get("index", False)
    # QX8 as mailbox pairs (`rows_poll`): QRDY with no store drain
    qx8, qx8s, qr_out, xql = c["qx8p"], c["qx8sp"], a["qr_out"], c["xl"]
    putw = c["mb"].put_words
    # waves 4 .. 7 would only mirror thread 255's poll
    if swave < 4:
        got = [w for pair in mbpoll(specs) for w in pair]  # [p][8 words]
        vals = [
            bf16_round(got[j].bitcast(fx.Float32) + got[8 + j].bitcast(fx.Float32))
            for j in range(8)
        ]
        xq = [
            ((tt * 8 + j) < Q_RANK).select(vals[j], fx.Float32(0.0)) for j in range(8)
        ]
        ssq = xq[0] * xq[0]
        for j in range_constexpr(1, 8):
            ssq = ssq + xq[j] * xq[j]
        ssq = butterfly(ssq, (32, 16, 8, 4, 2, 1))
        if lane == 0:
            fx.ptr_store(ssq, red + wave)
        if tt * 8 < Q_RANK:
            for h in range_constexpr(2):
                fx.ptr_store(
                    fx.Vector.from_elements(xq[4 * h : 4 * h + 4], fx.Float32).bitcast(
                        fx.Int32
                    ),
                    xql + tt * 8 + 4 * h,
                )
    gpu.barrier()
    if swave < Q_RANK // 256:
        tq = (fx.ptr_load(red + 0) + fx.ptr_load(red + 1)) + (
            fx.ptr_load(red + 2) + fx.ptr_load(red + 3)
        )
        rq = hw_rsq(
            div_rn(tq, fx.Float32(float(Q_RANK)), fx.Float32(1.0 / Q_RANK))
            + fx.Float32(EPS)
        )
        xv = fx.Vector(
            fx.ptr_load(xql + tid * 4, result_type=fx.Vector.make_type(4, fx.Int32))
        ).bitcast(fx.Float32)
        # (``layer.store_x8``'s recipe, word for word and code for code: the
        # integer |y| amax, no clamp under `mx_code`'s ceil codes but for a
        # group whose max is not finite; the bf16 rounding in integer steps)
        ys = [bf16_rne((xv[e] * rq) * qw[e]) for e in range(4)]
        amax = group_amax(ys, (1, 2, 4))
        code = mx_code(amax)
        mul = mx_mul(code)
        if const_expr(index):
            words = [
                fx.Vector.from_elements([ys[2 * i], ys[2 * i + 1]], fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)[0]
                for i in range(2)
            ]
            bo.buffer_store(
                fx.Vector.from_elements(words, fx.Int32),
                rsrc(qr_out),
                t * (Q_RANK // 2) + 2 * tid,
            )
        ps = [y * mul for y in ys]
        if amax.bitcast(fx.Int32) >= fx.Int32(0x7F800000):
            # (``layer.store_x8``'s) a group whose max is not finite: the clamp
            ps = [clamp_fp8(p) for p in ps]
        w0 = fp8_pack4(*ps)
        putw(qx8, t * QX_WORDS + tid, [w0])
        if tid % 8 == 0:
            putw(qx8s, t * (Q_RANK // 32) + tid // 8, [code])
    publish_pairs(c, c["qrdy"], t, flag_stride(c["S"]))
    gpu.barrier()


@traced
def stage_kv_k1(c, t):
    """`stage_qkv`'s kv half alone (the split plan's): token t's kv partials
    -> bf16 -> kv_norm -> RoPE -> the fp8_ds_mla record at slot_mapping[t],
    the same values and stores as `stage_qkv`'s."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    a, s = c["args"], c["S"]
    tt = fx.min(tid, 255)
    mine = tid < 256
    kw = [c["ldbf"](a["kvn_w"], tt * 2 + j) for j in range(2)]
    pos = ld_i32(a["pos"], 2 * t)
    slot = ld_i32(a["slot"], 2 * t)
    jr = tt - NOPE // 2
    is_rope = jr >= 0
    jj = fx.max(jr, 0)
    cs = is_rope.select(ld_f32(a["cos_sin"], pos * ROPE + jj), fx.Float32(1.0))
    sn = is_rope.select(ld_f32(a["cos_sin"], pos * ROPE + HALF + jj), fx.Float32(0.0))
    specs = [(c["qkvp"], (p * s + t) * QKV_ROWS + Q_RANK + tt * 2, 2) for p in range(2)]
    got = [w for pair in c["mb"].poll(specs) for w in pair]  # [p][2 words]
    xk = [
        bf16_round(got[j].bitcast(fx.Float32) + got[2 + j].bitcast(fx.Float32))
        for j in range(2)
    ]
    ssk = butterfly(xk[0] * xk[0] + xk[1] * xk[1], (32, 16, 8, 4, 2, 1))
    if (lane == 0) & mine:
        fx.ptr_store(ssk, red + 4 + wave)
    gpu.barrier()
    tk = (fx.ptr_load(red + 4) + fx.ptr_load(red + 5)) + (
        fx.ptr_load(red + 6) + fx.ptr_load(red + 7)
    )
    rk = hw_rsq(
        div_rn(tk, fx.Float32(float(KV_DIM)), fx.Float32(1.0 / KV_DIM))
        + fx.Float32(EPS)
    )
    kn = [bf16_round((xk[j] * rk) * kw[j]) for j in range(2)]
    e0 = bf16_round(kn[0] * cs - kn[1] * sn)
    e1 = bf16_round(kn[0] * sn + kn[1] * cs)
    amax = butterfly(fx.max(abs(e0), abs(e1)), (1, 2, 4, 8, 16), fx.max)
    rcode = ceil_exp(
        div_rn(
            fx.max(amax, fx.Float32(1e-4)),
            fx.Float32(FP8_MAX),
            fx.Float32(1.0 / FP8_MAX),
        )
    )
    inv = mx_mul(rcode)
    q0 = clamp_fp8(e0 * inv)
    q1 = clamp_fp8(e1 * inv)
    n0 = xshfl(q0, 1)
    n1 = xshfl(q1, 1)
    word = fp8_pack4(q0, q1, n0, n1)
    rope_word = (
        fx.Vector.from_elements([e0, e1], fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Int32)[0]
    )
    blk = a["swa_block"]
    sblock = slot // blk
    soff = slot % blk
    base = a["swa"] + fx.Int64(sblock) * fx.Int64(a["swa_stride"])
    rec = base + fx.Int64(soff * DATA)
    if mine & (tt % 32 == 0) & (tt < NOPE // 2):
        fx.ptr_store(rcode.bitcast(fx.Float32), red + 8 + tt // 32)
    gpu.barrier()
    if mine & (slot >= 0):
        if tt < NOPE // 2:
            if tt % 2 == 0:
                gstore(rec + fx.Int64(2 * tt), word, words=1)
        else:
            gstore(rec + fx.Int64(NOPE + 4 * (tt - NOPE // 2)), rope_word, words=1)
        if tt == 0:
            sb = [fx.ptr_load(red + 8 + b).bitcast(fx.Int32) for b in range(7)]
            w0 = sb[0] | (sb[1] << 8) | (sb[2] << 16) | (sb[3] << 24)
            w1 = sb[4] | (sb[5] << 8) | (sb[6] << 16)
            sc = base + fx.Int64(blk * DATA + soff * 8)
            gstore(sc, fx.Vector.from_elements([w0, w1], fx.Int32), words=2)
    gpu.barrier()


def split_flag(c, copy, t, ch):
    """The split norm's XRDY flag of (token t, column chunk ch) in flag copy
    `copy` (`layer._k1_split`), a pair index of the xrdy region: chunks 0
    and 1 at the (token, K half) flags' places, chunk 2 in the spare pairs
    of the copy's QRDY line (past its S flags), so the scratch layout is the
    one-CTA norm's."""
    s = c["S"]
    assert 2 * s <= flag_stride(s)
    xi = copy * flag_stride(WQKV_KPARTS * s) + WQKV_KPARTS * t + ch
    qi = c["split"]["qdelta"] + copy * flag_stride(s) + s + t
    return (ch == 2).select(qi, xi)


@traced
def store_plain_row(c, kn, cs, sn, slot, mine, tt):
    """This thread's kv pair (bf16, normed) -> RoPE in fp32 -> the plain fp8
    row at `slot`: every dim times 1 / kv_scale, saturated to e4m3, with no
    bf16 rounding after the RoPE, as vLLM's full-cache insert writes it
    (`fusedDeepseekV4FullCacheKernel`). Even threads store their pair and the
    next thread's as one word."""
    a = c["args"]
    e0 = kn[0] * cs - kn[1] * sn
    e1 = kn[0] * sn + kn[1] * cs
    inv = fx.Float32(1.0) / ld_f32(a["kv_scale"], 0)
    q0 = clamp_fp8(e0 * inv)
    q1 = clamp_fp8(e1 * inv)
    word = fp8_pack4(q0, q1, xshfl(q0, 1), xshfl(q1, 1))
    blk = a["swa_block"]
    page = a["swa"] + fx.Int64(slot // blk) * fx.Int64(a["swa_stride"])
    row = page + fx.Int64((slot % blk) * PLAIN_ROW)
    if mine & (slot >= 0) & (tt % 2 == 0):
        gstore(row + fx.Int64(2 * tt), word, words=1)


# ---------------------------------------------------------------- wq_b


@traced
def rows_poll(
    c,
    words_base,
    codes_base,
    stride_w,
    words,
    stride_g,
    groups,
    t0,
    n,
):
    """`rows_loads` of rows published as mailbox pairs (word w of row r at
    pair r * stride + w): the same registers, a 16 B item from two 16 B pair
    loads. Their flag is put with no wait on the pairs' stores, so every tag
    is checked: one load of every pair first (it shares the lines through the
    XCD's L2), then, while a tag is stale, device-scope polls (past a stale
    line in L2)."""
    tid = c["tid"]
    specs, counts = [], []
    for base, stride, width in (
        (words_base, stride_w, words),
        (codes_base, stride_g, groups),
    ):
        wq, rpr, rounds = span_items(width, n)
        row0, col = tile_map(tid, wq)
        a0 = col * 4 + t0 * stride
        for i in range(rounds):
            row = row0 + rpr * i
            if (i + 1) * rpr > n or rpr * wq < THREADS:
                row = fx.min(row, n - 1)
            p = row * stride + a0
            specs += [(base, p, 2), (base, p + 2, 2)]
        counts.append(rounds)
    # (a dynamic branch's body must not call a method of `c`)
    tag, poll = c["mb"].tag, c["mb"].poll
    first = [
        fx.Vector(bo.buffer_load(rsrc(b), i * 2, vec_width=4, dtype=T.i32))
        for b, i, _ in specs
    ]
    stale = first[0][1] != tag
    for v in first:
        stale = stale | (v[1] != tag) | (v[3] != tag)
    vals = [w for v in first for w in (v[0], v[2])]
    if stale:
        vals = [w for pair in poll(specs) for w in pair]
    out, k = [], 0
    for rounds in counts:
        regs = []
        for _ in range(rounds):
            regs.append(fx.Vector.from_elements(vals[k : k + 4], fx.Int32))
            k += 4
        out.append(regs)
    return out


def wqb_rope(c, task0, pos_t, n):
    """(cos, sin) of this thread's pair in `stage_wqb`'s epilogue over a tile
    of n rows (`pos_t`: its token's position; every task of the CTA shares
    the pair's dims: tasks BLOCKS apart are whole heads apart)."""
    a = c["args"]
    rp = c["tid"] % (ROWS // 2)
    dim = (task0 * ROWS) % HEAD_DIM + 2 * rp
    jj = fx.max((dim - NOPE) >> 1, 0)
    return ld_f32(a["cos_sin"], pos_t * ROPE + jj), ld_f32(
        a["cos_sin"], pos_t * ROPE + HALF + jj
    )


def wqb_pos(c, t0, n):
    """This thread's token position for `stage_wqb`'s epilogue of tile
    t0 .. t0 + n."""
    per = ROWS * n // 2
    tl = fx.min((c["tid"] % per) // (ROWS // 2), n - 1)
    return ld_i32(c["args"]["pos"], 2 * (t0 + tl))


@traced
def stage_wqb(c, task0, bops, t0, n, rope, settle=False, ntasks=None):
    """Rows 16 (task0 + BLOCKS k) .. of the rank's H x 512 query rows, every
    task k of the CTA: GEMVs -> bf16 -> GPT-J RoPE of a head's dims 448..
    (fp32) -> bf16 -> q (`settle`: `back.stage_woa`'s). `rope` None: each
    thread loads its own task's (cos, sin). `ntasks`: tasks past it store nothing."""
    tid, red, d = c["tid"], c["red"], c["d"]
    a = c["args"]
    nt = len(bops)
    for k in range_constexpr(nt):
        gemv_mfmas(
            c,
            Q_RANK,
            c["qxl"],
            c["qxsl"],
            red + k * RED,
            bops[k],
            rows=n,
            prefetch=c.get("split") is not None,
        )
    if const_expr(settle):
        rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    per = ROWS * n // 2  # bf16 pairs a task
    if tid < nt * per:
        k = tid // per
        u = tid % per
        rp = u % (ROWS // 2)
        tl = u // (ROWS // 2)
        t = plus(t0, tl)
        r0 = (task0 + BLOCKS * k) * ROWS + 2 * rp
        rk = red + k * RED
        v0 = bf16_round(row_sum(rk, 2 * rp, tl))
        v1 = bf16_round(row_sum(rk, 2 * rp + 1, tl))
        if const_expr(rope is not None):
            is_rope = (task0 * ROWS) % HEAD_DIM + 2 * rp >= NOPE
            cs, sn = rope
        else:
            dim = r0 % HEAD_DIM
            is_rope = dim >= NOPE
            jj = fx.max((dim - NOPE) >> 1, 0)
            pos_t = ld_i32(a["pos"], 2 * t)
            cs = ld_f32(a["cos_sin"], pos_t * ROPE + jj)
            sn = ld_f32(a["cos_sin"], pos_t * ROPE + HALF + jj)
        e0 = is_rope.select(v0 * cs - v1 * sn, v0)
        e1 = is_rope.select(v0 * sn + v1 * cs, v1)
        if const_expr(c["plain_fp8_kv"]):
            # vLLM's plain path hands its attention e4m3 q: the fp32 RoPE
            # output times q_scale_inv, saturated. A q row is [H x 512] bytes;
            # an even thread stores its pair and the next thread's.
            assert ntasks is None  # gfx950 only: the 256-CTA grid's one pass
            qi = ld_f32(a["q_scale_inv"], 0)
            zero = fx.Float32(0.0)
            lo = fp8_pack4(clamp_fp8(e0 * qi), clamp_fp8(e1 * qi), zero, zero)
            lo = lo & fx.Int32(0xFFFF)
            word = lo | (xshfl(lo, 1) << 16)
            if rp % 2 == 0:
                bo.buffer_store(word, rsrc(a["q"]), (t * d.q_rows + r0) // 4)
        else:
            word = (
                fx.Vector.from_elements([e0, e1], fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)[0]
            )
            if const_expr(ntasks is None):
                bo.buffer_store(word, rsrc(a["q"]), (t * d.q_rows + r0) // 2)
            else:
                # a task past the stage (the grid's last pass): no row of q
                live = task0 + BLOCKS * k < ntasks
                if live:
                    bo.buffer_store(word, rsrc(a["q"]), (t * d.q_rows + r0) // 2)
    gpu.barrier()


# ---------------------------------------------------------------- kernel


def front_lds(s: int, d: Dims, q_words: int = 0):
    """K1's LDS (the attention front's stages). `q_words`: `xl` holds at
    least that many words (`stage_q_k1`'s row of q)."""
    rows = tile_rows(s)
    # a pass's wq_b tasks: the 256-CTA grid's a CTA, whatever the grid
    wqb_per_cta = d.wqb_tasks // GRID_MAX

    @fx.struct
    class FrontLds:
        red: fx.Array[fx.Float32, wqb_per_cta * RED + 16, 16]
        qxl: fx.Array[fx.Int32, rows * lds_row(QX_WORDS), 16]
        qxsl: fx.Array[fx.Int32, rows * lds_row(Q_RANK // 32), 16]
        xl: fx.Array[fx.Int32, max(rows * lds_row(KWORDS), q_words), 16]
        xsl: fx.Array[fx.Int32, rows * lds_row(KGROUPS), 16]

    return FrontLds


def front_context(key, lds, args: dict, scratch, tag, layout=None) -> dict:
    """The front stages' context: LDS views, mailbox (tag `tag`), scratch
    regions, arguments (`args`: the kernel's, by name)."""
    s, d = key.tokens, Dims(key.tp)
    tid = fx.thread_idx.x
    c = {
        "S": s,
        "tid": tid,
        "bid": fx.block_idx.x,
        "lane": tid % 64,
        "wave": tid // 64,
        "red": lds.red.ptr,
        "xl": lds.xl.ptr,
        "xsl": lds.xsl.ptr,
        "qxl": lds.qxl.ptr,
        "qxsl": lds.qxsl.ptr,
        "mb": Mailbox(tag),
        "d": d,
        "ratio": key.ratio,
        "swa_width": key.swa_width,
        "tuned": key.tuned,
        "plain_fp8_kv": key.plain_fp8_kv,
        "ldbf": lambda ptr, i: fx.Float32(
            fx.BFloat16(bo.buffer_load(rsrc(ptr), i, vec_width=1, dtype=T.bf16))
        ),
        "args": args,
    }
    for region, (off, _) in (layout or front_scratch(s, d)).items():
        c[region] = scratch + fx.Int64(off)
    return c


@traced
def run_front(
    c,
    key,
    bid,
    x8_given=False,
    before_wqkv=None,
    after_wqkv=None,
    before_wqb=None,
    after_wqkv_stage=None,
):
    """The front's stages on this CTA. `x8_given`: a stage before this one
    (the mono layer's seam norm) publishes X8 / XRDY for every token (no input
    quantization here). `before_wqkv()` runs ahead of the wqkv weights' loads
    (a latency-critical stage of the caller's), `after_wqkv()` right after."""
    s = key.tokens
    wqb_tasks = Dims(key.tp).wqb_tasks
    a = c["args"]
    tid = c["tid"]
    tiles = token_tiles(s)
    # wq_b: passes of wqb_per_cta tasks (the 256-CTA grid's one pass)
    wqb_per_cta = wqb_tasks // GRID_MAX
    wqb_passes = cdiv(cdiv(wqb_tasks, BLOCKS), wqb_per_cta)
    # every pass's every task in the stage on every CTA: no task predicate
    wqb_exact = wqb_tasks == BLOCKS * wqb_per_cta * wqb_passes
    n_wqkv = WQKV_TASKS * WQKV_KPARTS  # 224
    # past one pass a CTA runs its wqkv units one after the other (a grid of
    # fewer than 224 CTAs); the CTAs with fewer units take the key table
    wqkv_passes = cdiv(n_wqkv, BLOCKS)
    free0 = n_wqkv % BLOCKS  # the first CTA with a wqkv unit fewer than CTA 0
    n_free = BLOCKS - free0  # those CTAs: xq, kt
    assert wqkv_passes == 1 or x8_given  # the xq stages assume one unit a CTA
    # the tuned front is the 256-CTA layout's (`MonoBuild.tuned_front`)
    assert not key.tuned or BLOCKS == GRID_MAX
    # The q / kv norms run on wqkv CTAs, their partials' wait behind the wq_b
    # weights that are due by then anyway; tuned on the CTAs without a wqkv
    # part, whose wq_b weights land long before the partials.
    QKV0 = n_wqkv if key.tuned else 0
    WQB0 = 0
    in_cta_quant = s <= TILE and not x8_given
    xq_stage = s > TILE and not x8_given
    xq_units = WQKV_KPARTS * s
    xq_per = (xq_units + n_free - 1) // n_free
    stamp(c, 0)

    # ---- Loads complete in issue order, so every CTA issues its latency-
    # critical loads before its later stages' weights: a wqkv CTA its first
    # input tile and its wqkv part, the next tiles while it quantizes, then
    # its wq_b tasks; a CTA with a key-table task those after that work.
    # Tuned, the wq_b weights are issued once a CTA's wqkv part is done (past
    # one token tile): any earlier wait would also take them.
    wqkv_unit = first_task(bid, 0)
    has_wqkv = wqkv_unit < n_wqkv
    task = fx.min(wqkv_unit, n_wqkv - 1) % WQKV_TASKS
    part = fx.min(wqkv_unit, n_wqkv - 1) // WQKV_TASKS
    wqb_task = first_task(bid, WQB0)
    free = bid - free0
    is_free = free >= 0
    if const_expr(in_cta_quant):
        xregs = [x_half_loads(c, part, has_wqkv, *tiles[0])]
    if const_expr(xq_stage):
        xunits = [free + n_free * i for i in range(xq_per)]
        xlive = [is_free & (u < xq_units) for u in xunits]
        xq_regs = [
            xq_loads(c, fx.min(fx.max(u, 0), xq_units - 1), lv)
            for u, lv in zip(xunits, xlive)
        ]
    if const_expr(before_wqkv is not None):
        before_wqkv()
    split = c.get("split")
    if const_expr(split is not None):
        # the split plan: the wqkv weights a chunk at a time (`wqkv_chunk`),
        # the first here, the rest past `after_wqkv`, each once this wave's
        # last one landed, so the seam's hops queue behind a third of the stream
        kops = wqkv_chunk(c, task, part, 0, has_wqkv)
    else:
        kops = gemv_loads(
            c,
            a["wqkv"],
            a["wqkv_s"],
            HIDDEN,
            task * ROWS,
            kbeg=part * KSTEPS,
            nsteps=KSTEPS,
            pred=has_wqkv,
        )
    if const_expr(after_wqkv is not None):
        after_wqkv()
    if const_expr(split is not None):
        for j in range_constexpr(1, WQKV_CHUNKS):
            if has_wqkv:
                rocdl.s_waitcnt(vmcnt=0)
            kops = kops + wqkv_chunk(c, task, part, j, has_wqkv)
    if const_expr(xq_stage):  # noqa: SIM102 (a build-time and a run-time test)
        if is_free:
            for i in range_constexpr(xq_per):
                stage_xq(
                    c, fx.min(fx.max(xunits[i], 0), xq_units - 1), xq_regs[i], xlive[i]
                )
            rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()
            # tuned: thread j xq_per + i copy j's flag of unit i
            if tid < xq_per * (COPIES if key.tuned else 1):
                u = free + n_free * (tid % xq_per if key.tuned else tid)
                if u < xq_units:
                    cp = tid // xq_per * flag_stride(xq_units) if key.tuned else 0
                    c["mb"].put(c["xrdy"], on_copy(cp, u), fx.Int32(1))
    if const_expr(not c.get("index", False)):
        # an index source's top-k comes after this launch: K2 builds its table
        for t in range(is_free.select(free, fx.Int32(s)), s, n_free):
            stage_kt(c, t)
    stamp(c, 1)
    poss = [wqb_pos(c, t0, n) for t0, n in tiles]

    # ---- wqkv_a: one (row tile, K half) a CTA, every token tile; the wq_b
    # weights issued behind the input rows' loads
    def wqb_weights(p=0):
        ts = [wqb_task + BLOCKS * (p * wqb_per_cta + i) for i in range(wqb_per_cta)]
        return [
            gemv_loads(
                c,
                a["wqb"],
                a["wqb_s"],
                Q_RANK,
                (t if wqb_exact else fx.min(t, wqb_tasks - 1)) * ROWS,
                pred=None if wqb_exact else t < wqb_tasks,
                vscale=split is not None,
            )
            for t in ts
        ]

    if const_expr(in_cta_quant):
        if has_wqkv:
            quant_x_half(c, xregs[0], tiles[0][1])
        bops = wqb_weights()
        if has_wqkv:
            stage_wqkv(c, task, part, kops, *tiles[0], has_wqkv)
    elif const_expr(split is not None):
        # (one token tile) a wqkv CTA waits on its X8 chunks' flags (a (token,
        # chunk): K half `part` takes chunks part and part + 1 of every
        # token), then its rows into LDS and its part; the wq_b weights go
        # out past it (issued earlier they slow the rows and the part)
        assert len(tiles) == 1
        if has_wqkv:
            await_flags(
                c,
                c["xrdy"],
                2 * s,
                lambda u: split_flag(c, bid % COPIES, u >> 1, part + (u & 1)),
            )
        # (names of their own: the tuned branch's rows assigned in its
        # dynamic `if` must not exist before it)
        sxw = (c["x8"], c["x8s"], X_WORDS, part * KWORDS)
        sxg = (KWORDS, X_GROUPS, part * KGROUPS, KGROUPS)
        sregs = rows_loads(c, *sxw, *sxg, tiles[0][0], tiles[0][1], pred=has_wqkv)
        if has_wqkv:
            rows_store(c, sregs, KWORDS, KGROUPS, c["xl"], c["xsl"], tiles[0][1])
            stage_wqkv(c, task, part, kops, *tiles[0], has_wqkv)
        bops = wqb_weights()
    elif const_expr(key.tuned):
        # only a CTA with a wqkv part waits on X8 (its copy of the flags), and
        # the wq_b weights go out past its part: loads complete in issue
        # order, so the rows' or the wqkv weights' wait would also take them
        if has_wqkv:
            xcopy = flag_copy(c, bid, flag_stride(xq_units))
            await_flags(
                c, c["xrdy"], s, lambda u: on_copy(xcopy, WQKV_KPARTS * u) + part
            )
            xw = (c["x8"], c["x8s"], X_WORDS, part * KWORDS)
            xg = (KWORDS, X_GROUPS, part * KGROUPS, KGROUPS)
            regs = rows_loads(c, *xw, *xg, tiles[0][0], tiles[0][1], pred=has_wqkv)
            for ti in range_constexpr(len(tiles)):
                t0, n = tiles[ti]
                rows_store(c, regs, KWORDS, KGROUPS, c["xl"], c["xsl"], n)
                if const_expr(ti + 1 < len(tiles)):
                    t1, n1 = tiles[ti + 1]
                    regs = rows_loads(c, *xw, *xg, t1, n1, pred=has_wqkv)
                settle = ti + 1 < len(tiles)
                stage_wqkv(c, task, part, kops, t0, n, has_wqkv, settle=settle)
        bops = wqb_weights()
    else:
        await_flags(c, c["xrdy"], s, lambda u: WQKV_KPARTS * u + part)
        xr = (
            c["x8"],
            c["x8s"],
            X_WORDS,
            part * KWORDS,
            KWORDS,
            X_GROUPS,
            part * KGROUPS,
            KGROUPS,
        )
        regs = rows_loads(c, *xr, tiles[0][0], tiles[0][1], pred=has_wqkv)
        # one wqkv pass: the first wq_b pass's weights in flight under it
        if const_expr(len(tiles) == 1 and wqkv_passes == 1):
            bops = wqb_weights()
        for ti in range_constexpr(len(tiles)):
            t0, n = tiles[ti]
            rows_store(c, regs, KWORDS, KGROUPS, c["xl"], c["xsl"], n)
            if const_expr(ti + 1 < len(tiles)):
                t1, n1 = tiles[ti + 1]
                regs = rows_loads(c, *xr, t1, n1, pred=has_wqkv)
            if const_expr(ti + 2 == len(tiles) and wqkv_passes == 1):
                bops = wqb_weights()
            stage_wqkv(c, task, part, kops, t0, n, has_wqkv)
        # the CTA's further wqkv units (BLOCKS apart), each its weights, its K
        # half's input rows and every token tile
        for k in range_constexpr(1, wqkv_passes):
            unit_k = wqkv_unit + BLOCKS * k
            has_k = unit_k < n_wqkv
            task_k = fx.min(unit_k, n_wqkv - 1) % WQKV_TASKS
            part_k = fx.min(unit_k, n_wqkv - 1) // WQKV_TASKS
            kops_k = gemv_loads(
                c,
                a["wqkv"],
                a["wqkv_s"],
                HIDDEN,
                task_k * ROWS,
                kbeg=part_k * KSTEPS,
                nsteps=KSTEPS,
                pred=has_k,
            )
            await_flags(c, c["xrdy"], s, lambda u, pk=part_k: WQKV_KPARTS * u + pk)
            xr_k = (
                c["x8"],
                c["x8s"],
                X_WORDS,
                part_k * KWORDS,
                KWORDS,
                X_GROUPS,
                part_k * KGROUPS,
                KGROUPS,
            )
            regs = rows_loads(c, *xr_k, tiles[0][0], tiles[0][1], pred=has_k)
            for ti in range_constexpr(len(tiles)):
                t0, n = tiles[ti]
                rows_store(c, regs, KWORDS, KGROUPS, c["xl"], c["xsl"], n)
                if const_expr(ti + 1 < len(tiles)):
                    t1, n1 = tiles[ti + 1]
                    regs = rows_loads(c, *xr_k, t1, n1, pred=has_k)
                stage_wqkv(c, task_k, part_k, kops_k, t0, n, has_k)
    stamp(c, 2)
    if const_expr(after_wqkv_stage is not None):
        cast("Callable[[], None]", after_wqkv_stage)()
    late = c.get("after_wqkv_part")  # the caller's work held back from the part
    if const_expr(late is not None):
        late()

    # ---- q / kv norms, KV insert (split: the q half on the QKV0 CTAs, the
    # kv half on others, so no wq_b task waits behind a KV insert)
    if const_expr(split is not None):
        for t in range(first_task(bid, QKV0), s, BLOCKS):
            stage_q_k1(c, t)
        for t in range(first_task(bid, split["kv0"]), s, BLOCKS):
            stage_kv_k1(c, t)
    else:
        for t in range(first_task(bid, QKV0), s, BLOCKS):
            stage_qkv(c, t)
    stamp(c, 3)
    if const_expr(before_wqb is not None):
        cast("Callable[[], None]", before_wqb)()

    # ---- wq_b: every task's rows of a token tile at a time, the next
    # tile's rows in flight
    # `BLOCKS` tasks apart are whole heads apart: one RoPE pair a thread
    if const_expr(BLOCKS * ROWS % HEAD_DIM == 0):
        ropes = [
            wqb_rope(c, wqb_task, poss[ti], tiles[ti][1]) for ti in range(len(tiles))
        ]
    else:
        # a CTA's tasks at different dims of their heads: each thread its
        # task's (cos, sin), in stage_wqb's epilogue
        ropes = [None] * len(tiles)
    qcopy = flag_copy(c, bid, flag_stride(s))
    await_flags(c, c["qrdy"], s, lambda u: on_copy(qcopy, u))
    qx = (c["qx8"], c["qx8s"], QX_WORDS, 0, QX_WORDS, Q_RANK // 32, 0, Q_RANK // 32)

    def q_rows(t0, n):
        if const_expr(c.get("qx8p") is not None):
            # the split plan's q half put them as pairs (`stage_q_k1`)
            qp = (c["qx8p"], c["qx8sp"], QX_WORDS, QX_WORDS, Q_RANK // 32, Q_RANK // 32)
            return rows_poll(c, *qp, t0, n)
        return rows_loads(c, *qx, t0, n)

    for p in range_constexpr(wqb_passes):
        if const_expr(p > 0 or wqkv_passes > 1):
            bops = wqb_weights(p)
        task_p = wqb_task + BLOCKS * wqb_per_cta * p
        regs = q_rows(*tiles[0])
        for ti in range_constexpr(len(tiles)):
            t0, n = tiles[ti]
            rows_store(c, regs, QX_WORDS, Q_RANK // 32, c["qxl"], c["qxsl"], n)
            if const_expr(ti + 1 < len(tiles)):
                regs = q_rows(*tiles[ti + 1])
            settle = key.tuned and ti + 1 < len(tiles)
            ntasks = None if wqb_exact else wqb_tasks
            stage_wqb(c, task_p, bops, t0, n, ropes[ti], settle=settle, ntasks=ntasks)
    stamp(c, 4)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
# ruff: noqa: B008, E501

# Vendored from AMD's Muse Spark FlyDSL monokernel kernels (mk/k3.py):
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""K3: one Muse Spark decoder layer for S = 8 / 16 rows as one persistent launch.

One rank of a TP = EP = 8 group (rank r owns experts [32 r, 32 r + 32)), 256 CTAs x 512
threads, everything between two attention cores:

    [attention]  optional: this layer's verify attention (attn_frag.py) at the head
    O      o-norm x sigmoid(gate) -> o_proj rows 32 b .. over this rank's K slice; the bf16
           partial goes to the owner rank of the column block (b // 32): reduce-scatter
    AB     the owner sums the 8 partials in rank order and all-gathers the reduced o and its
           norm partials; every CTA: post-attention norm, gated residual on the fp32 stream,
           pre-FFN norm -> ffn_in (one token-reduction round for both norms)
    A      router logits (fp32) + pre_expert_proj of this rank's shard, K in 8 parts over
           8-CTA groups; K part 0 sums the group's parts and pushes its logits and h_raw
           to every rank's peer buffer
    route  every CTA routes every token (identical top-8), the local experts' picks
    C, D   gate_up / down of the local experts: MXFP4 weights in vLLM's shuffled layouts,
           decoded in registers, or row-major bf16 weights (bf16_row); bf16 MFMA
    E      per-pick post-expert norm and weighted sum -> the EP partial, reduce-scattered to
           the block owner, summed in rank order, all-gathered (part_out: the partial).
           16 rows with EP ring1 (in-stream combine): the down tasks push their z rows and
           ss partials to every rank as they finish; every rank combines whole rows
           locally (part_out: the combined row)
    F      post_expert_proj (this rank's 1024 rows, K in 4 parts) -> every rank
    G      post-FFN norm, gated residual, the next layer's input norm -> stream (fp32) and
           the next attention input (bf16)
    QKV    the next layer's qkv + gate GEMV (K in eighths); the owners finish whole heads:
           qk-norm, RoPE (next_rope), q out, bf16 K / V into vLLM's LBHNC KV cache.
           The model's last layer (`last`) ends at G with the residual stream

Peer regions are double buffered by tag parity; tag = epoch * 64 + layer + 1 with the
epoch bumped in lockstep by every rank once per forward.
"""

from dataclasses import dataclass
from functools import partial

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.kernels_common import LOG2E
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64

from . import compiled_once
from .dev import (
    BLOCKS,
    CM_DEV,
    CM_NT,
    CM_SYS,
    OOB_BOUND,
    THREADS,
    WAVES,
    ballot,
    bf16_pair,
    bf16_round,
    bf_hi,
    bf_lo,
    bpermute,
    butterfly,
    e4m3_dword,
    e4m3x4_bf16,
    e8m0_f32,
    fp4x8_bf16,
    fresh,
    hw_exp2,
    hw_rsq,
    ld_f32,
    ld_i32,
    ld_i32_if,
    ld_vec,
    ld_vec_if,
    mb_poll,
    mb_put,
    mb_put_if,
    mb_put_sys,
    mfma_bf16,
    o_apply,
    o_ss,
    permlane_swap,
    popcount,
    readlane,
    reduce_scatter_all,
    rsrc,
    st_if,
    traced,
    uniform,
    wave_incl_scan,
    wave_max_i32,
    xshfl,
)

HID = 8192
DM = 4096
INTER = 4096
E = 256
TOPK = 8
W = 8  # ranks in the TP = EP group
EL = E // W  # local experts
ROUTE_EPS = 1e-15
PRE_EPS = 1e-5
POST_EPS = 1e-8
XPAD = 8
HROW = DM + XPAD
AROW = INTER + XPAD
KCH = 128
FCH = 256
W2_BYTES = EL * DM * (INTER // 2)
W2S_BYTES = EL * DM * (INTER // 32)
KQ = 8  # stage-A K split (CTAs a group)
NG = BLOCKS // KQ  # stage-A groups
XQ = HID // KQ  # stage-A K a CTA
XQROW = XQ + XPAD
TL_POINTS = 16
REGION_IDS = {
    "logit": 1,
    "hf": 2,
    "a": 3,
    "z": 4,
    "ss": 5,
    "px": 6,
    "moep": 7,
    "mf": 8,
    "py": 9,
    "y": 10,
}
HEALTH_WORDS = 8 + 8 * BLOCKS
HQ, HKV, HD = 128 // W, 16 // W, 64  # q / kv heads a rank
QROWS, KROWS = HQ * HD, HKV * HD
QKV_ROWS = QROWS + 2 * KROWS  # qkvg rows a rank: q 1024 | k 128 | v 128 | gate 1024
QKVG_ROWS = QKV_ROWS + QROWS
OK_K = HID // W  # o_proj K a rank
NQTILES = QKVG_ROWS // 16  # qkvg 16-row tiles a rank
# qkvg tiles a CTA group (32 groups x 8 K eighths; the last group padded)
NQT = -(-NQTILES // 32)


def bf_tile_load_mma(wbase, row16, ldk, k, lane, cm=CM_NT):
    """16 rows (row16 ..) x 128 K (k ..) of a row-major bf16 [*, ldk] weight, loaded straight in the
    16x16x32 bf16 MFMA A-operand layout: element qq (of 4) is the operand of MFMA step qq (lane l = row
    l % 16, K 32 qq + 8 (l / 16) .. + 8), 16 rows x 64 B an instruction. The same operand values as
    bf_tile_load + bf_mma_operand (bit-identical results) without the 8 ds_bpermute a step."""
    rowm = row16 + lane % 16
    kk = k + 8 * (lane // 16)
    return [ld_vec(wbase, (rowm * ldk + kk + 32 * qq) // 2, 4, cm) for qq in range(4)]


def bf_mma_operand(ops, qq, lane):
    """Coalesced bf16 weight registers (4 instructions: rows 8 blk + lane / 8, 16 B at
    128 h + 16 (lane % 8)) -> the MFMA A operand of step qq (K 32 qq + 8 g of row r)."""
    r = lane % 16
    g = lane // 16
    h = qq // 2
    src = 8 * (r % 8) + 4 * (qq % 2) + g
    hi = r >= 8
    ws = []
    for jj in range_constexpr(4):
        pa = bpermute(ops[h][jj], src)
        pb = bpermute(ops[2 + h][jj], src)
        ws.append(hi.select(pb, pa))
    return fx.Vector.from_elements(ws, fx.Int32)


def bf_tile_load(wbase, row16, ldk, k, lane):
    """16 rows (row16 ..) x 128 K (k ..) of a row-major bf16 [*, ldk] weight, coalesced."""
    out = []
    for blk in range_constexpr(2):
        rowc = row16 + 8 * blk + lane // 8
        for h in range_constexpr(2):
            out.append(
                ld_vec(wbase, (rowc * ldk + k + 64 * h + 8 * (lane % 8)) // 2, 4, CM_NT)
            )
    return out


def f8_tile_load(wbase, row16, ldk, k, lane, sbase):
    """16 rows (row16 ..) x 128 K (k ..) of a row-major e4m3 [*, ldk] weight with fp32 row
    scales at sbase, in a K-permuted MFMA A-operand layout: lane l = row l % 16 holds bytes
    16 g + 64 j .. + 16 (g = l / 16, j = 0, 1), two 16 B loads; MFMA step qq reads K
    kofs(g, qq). Plus the scales of the lane's accumulator rows (row16 + 4 g ..)."""
    rowm = row16 + lane % 16
    g = lane // 16
    ops = [
        ld_vec(wbase, (rowm * ldk + k + 16 * g + 64 * j) // 4, 4, CM_NT)
        for j in range(2)
    ]
    ops.append(ld_vec(sbase, row16 + 4 * g, 4))
    return ops


def f8_mma_operand(ops, qq, lane):
    """f8_tile_load registers -> the bf16 A operand of MFMA step qq (exact widening)."""
    j, h = qq // 2, qq % 2
    words = e4m3x4_bf16(ops[j][2 * h]) + e4m3x4_bf16(ops[j][2 * h + 1])
    return fx.Vector.from_elements(words, fx.Int32)


def kofs(g, qq):
    """K offset (in a 128-K chunk) of lane group g's 8 elements in MFMA step qq under
    the K permutation of f8_tile_load (the B operand must use the same one)."""
    return 16 * g + 64 * (qq // 2) + 8 * (qq % 2)


def row_scale(acc, ops, f8):
    """An f8 tile's partial accumulator times its rows' scales."""
    if not f8:
        return acc
    sc = ops[2]
    return fx.Vector.from_elements(
        [acc[d] * sc[d].bitcast(fx.Float32) for d in range(4)], fx.Float32
    )


@traced
def route_token_reg(tkns, bias_v, lgss, tid, lane, rt):
    """Tokens `tkns` (this wave's), interleaved for ILP: sigmoid + bias, top-8 in
    registers, renorm -> rid / rw. 8 rounds of a wave max over the lanes' sorted heads,
    the lowest expert id among equal keys wins (picks in rank order: score
    descending, then id), the winner's key is cleared. The renorm sums in rank
    order."""
    T_ = len(tkns)
    IMIN = fx.Int32(-2147483648)
    keys, sigs = [], []
    for x_ in range_constexpr(T_):
        kx, sx = [], []
        for i in range_constexpr(4):
            lg = lgss[x_][i].bitcast(fx.Float32)
            sg = fx.Float32(1.0) / (fx.Float32(1.0) + hw_exp2(lg * fx.Float32(-LOG2E)))
            sc = sg + bias_v[i]
            live = sc == sc  # NaN ranks last
            b = live.select(sc, fx.Float32(-3.0e38)).bitcast(fx.Int32)
            # okey's unsigned order as a signed int
            kx.append((b < fx.Int32(0)).select(b ^ fx.Int32(0x7FFFFFFF), b))
            sx.append((sg == sg).select(sg, fx.Float32(0.0)))
        keys.append(kx)
        sigs.append(sx)
    # each lane's 4 (key, i, sig) sorted by key descending, then i ascending: the
    # head is the lane's next pick under the wave's rule
    ids = []
    for x_ in range_constexpr(T_):
        k, sg = keys[x_], sigs[x_]
        ix = [fx.Int32(i) for i in range(4)]
        for a, b in ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2)):
            c = (k[b] > k[a]) | ((k[b] == k[a]) & (ix[b] < ix[a]))
            for v in (k, ix, sg):
                v[a], v[b] = c.select(v[b], v[a]), c.select(v[a], v[b])
        ids.append(ix)
    es = [[] for _ in range(T_)]
    ss = [[] for _ in range(T_)]
    for _ in range_constexpr(TOPK):
        for x_ in range_constexpr(T_):
            k, ix, sg = keys[x_], ids[x_], sigs[x_]
            m = wave_max_i32(k[0])
            top = k[0] == m
            bt = ballot(top)
            src = fx.Int32(0)
            if popcount(bt) == 1:
                src = fx.Int32(fx.cttz(bt))
            else:
                # heads tied at the max: the lowest expert id (i, then lane)
                tb = [ballot(top & (ix[0] == q)) for q in range(4)]
                e = fx.Int32(192) + fx.Int32(fx.cttz(tb[3]))
                for q in range_constexpr(2, -1, -1):
                    e = (tb[q] != fx.Int64(0)).select(
                        fx.Int32(64 * q) + fx.Int32(fx.cttz(tb[q])), e
                    )
                src = e & 63
            src = uniform(src)
            # the pick's i and sig: off the next round's chain (it needs src only)
            es[x_].append(readlane(ix[0], src) * 64 + src)
            ss[x_].append(readlane(sg[0], src))
            pop = lane == src
            for v, z in ((k, IMIN), (ix, fx.Int32(0)), (sg, fx.Float32(0.0))):
                for q in range_constexpr(3):
                    v[q] = pop.select(v[q + 1], v[q])
                v[3] = pop.select(z, v[3])
    # lane r < TOPK renormalizes and stores pick r (every lane forms the same total)
    for x_ in range_constexpr(T_):
        total = fx.Float32(0.0)
        for r in range_constexpr(TOPK):
            total = total + ss[x_][r]
        total = total + fx.Float32(ROUTE_EPS)
        e_, s_ = es[x_][0], ss[x_][0]
        for r in range_constexpr(1, TOPK):
            e_ = (lane == r).select(es[x_][r], e_)
            s_ = (lane == r).select(ss[x_][r], s_)
        if lane < TOPK:
            fx.ptr_store(
                fx.min(fx.max(e_, 0), fx.Int32(E - 1)),
                rt["rid"] + (tkns[x_] * TOPK + lane),
            )
            fx.ptr_store(s_ / total, rt["rw"] + (tkns[x_] * TOPK + lane))


def sel_peer(pl, d):
    p = pl[0]
    for r_ in range_constexpr(1, W):
        p = (d == r_).select(pl[r_], p)
    return p


def fp4_mma(ops, base, bl, brow, lane, acc, c, jpar, rows, row0=0):
    """Chunk c (256 K) of a 16-row MXFP4 group: 8 MFMA steps, B column n = LDS row row0 + n (at
    most rows - 1: columns past the expert's picks read some row, their outputs are never stored).
    `jpar`: the task's 16-row group parity (j & 1), for the shuffled scales."""
    g = lane // 16
    t = fx.min(row0 + lane % 16, rows - 1)
    sw = ops[base + 2]
    # a = the dword of the lane's lower-half partner (K block % 4 = 2 (g % 2)), b = of the upper-half one
    # (2 (g % 2) + 1); the byte = 2 (g // 2) (K block + 4) + the row group parity (rows + 16)
    sa_, sb_ = permlane_swap(32, sw, sw)
    shs = (g // 2) * 16 + jpar * 8
    s0 = e8m0_f32((sa_ >> shs) & 0xFF)
    s1 = e8m0_f32((sb_ >> shs) & 0xFF)
    # loaded (shuffled): vector q lane 16 p + r' = row r', piece 4 q + p; MFMA lane 16 g + r wants row r
    # pieces 2 g, 2 g + 1: X0 = [V0 p0, V0 p2, V1 p0, V1 p2], X1 = [V0 p1, V0 p3, V1 p1, V1 p3] (16-lane
    # rows) = permlane32_swap then permlane16_swap, no bpermute
    x0, x1 = [], []
    for jj in range_constexpr(4):
        a_, b_ = permlane_swap(32, ops[base][jj], ops[base + 1][jj])
        p_, q_ = permlane_swap(16, a_, b_)
        x0.append(p_)
        x1.append(q_)
    xs = [x0, x1]
    for d in range_constexpr(8):
        word = xs[d // 4][d % 4]
        a = fp4x8_bf16(word, s0 if d < 4 else s1)
        kk = FCH * c + 64 * g + 8 * d
        b = fx.Vector(
            fx.ptr_load(
                bl + (t * brow + kk) // 2,
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
        ).bitcast(fx.BFloat16)
        acc = mfma_bf16(a, b, acc)
    return acc


def o_gate(xv, gv):
    """o-norm (over the head's 8 lanes) x sigmoid(gate) of 8 bf16 (4 pair words xv, gv) -> 4 words."""
    return o_apply(xv, gv, butterfly(o_ss(xv), (1, 2, 4)), HD, PRE_EPS)


def mx_chunk(ok, w, ws, rbase, k, c, lane, g, r, nbytes, sbytes):
    """Rows rbase .. rbase + 16 x K chunk c (256) of a shuffled MXFP4 [*, k] weight w and its e8m0
    scales ws: 2 dwordx4 + 1 scale dword. vLLM shuffle_weight((16, 16)): lane L reads the 16 B at
    16 L of the 1 KB block (16 rows x K bytes 64 (2 c + q) ..): one instruction = 1 KB contiguous;
    fp4_mma's permlane swaps map the pieces to the MFMA lanes. e8m0_shuffle: lane 16 g + r reads
    the dword (rbase // 32, c, K block % 4 = 2 (g % 2) + g // 2, row r): rows r, r + 16 x K blocks
    of 4 apart; 64 lanes = 256 B contiguous (kernel_s_dword)."""
    wb = (rbase * (k // 2) + (2 * c) * 1024 + lane * 16) // 4
    ops = [
        ld_vec_if(ok, w, wb, 4, nbytes, CM_NT),
        ld_vec_if(ok, w, wb + 256, 4, nbytes, CM_NT),
    ]
    sdw = (rbase >> 5) * (8 * (k // 32)) + 64 * c + 16 * (2 * (g % 2) + g // 2) + r
    return ops + [ld_i32_if(ok, ws, sdw, sbytes)]


def bf_chunk(ok, w, rbase, ld, c, lane, nbytes):
    """Rows rbase .. rbase + 16 x K chunk c (256) of a bf16 weight w, rows ld apart: 8 dwordx4,
    each 4 rows x 256 B (8 whole 128 B lines). Of a K half's 4 loads, load i holds rows
    4 ((lane / 4) % 4) + i, the 16 B pieces 4 (lane / 16) + lane % 4. `ok` false: zeros, no
    access."""
    out = []
    for h2 in range_constexpr(2):
        for i in range_constexpr(4):
            row = rbase + 4 * ((lane // 4) % 4) + i
            kk = FCH * c + KCH * h2 + 32 * (lane // 16) + 8 * (lane % 4)
            out.append(ld_vec_if(ok, w, (row * ld + kk) // 2, 4, nbytes, CM_NT))
    return out


def quad_transpose(x, lane):
    """x[i] (4 words) of lane 4 q + p -> x[p] of lane 4 q + i: 4 loads x the 4 lanes of a quad,
    in two rounds of a DPP move selected into its partner (no ds_bpermute)."""
    for off in (1, 2):
        lo = (lane & off) == 0
        hi = (lane & off) != 0
        y = list(x)
        for i in range(4):
            if not i & off:
                u, v = x[i], x[i | off]
                y[i] = [lo.select(a, xshfl(b, off)) for a, b in zip(u, v)]
                y[i | off] = [hi.select(b, xshfl(a, off)) for a, b in zip(u, v)]
        x = y
    return x


def bf_mma(ops, base, bl, brow, lane, acc, c, rows, row0=0):
    """bf_chunk's K chunk c (ops[base ..]) x B: 8 MFMA steps, B column n = LDS row row0 + n (at
    most rows - 1, as fp4_mma). Step qq of a K half: lane l = row l % 16, K 32 (l / 16) + 8 qq."""
    t = fx.min(row0 + lane % 16, rows - 1)
    for h2 in range_constexpr(2):
        loads = [[ops[base + 4 * h2 + i][j] for j in range(4)] for i in range(4)]
        steps = quad_transpose(loads, lane)
        for qq in range_constexpr(4):
            kk = FCH * c + KCH * h2 + 32 * (lane // 16) + 8 * qq
            b = fx.Vector(
                fx.ptr_load(
                    bl + (t * brow + kk) // 2,
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
            ).bitcast(fx.BFloat16)
            a = fx.Vector.from_elements(steps[qq], fx.Int32).bitcast(fx.BFloat16)
            acc = mfma_bf16(a, b, acc)
    return acc


def dn_loads(w2, w2s, w_post, etab, task, lane, wave, ok, nv=None, rep: tuple = ()):
    """Task (u, j)'s w2 operands for this wave (expert etab[u], u clamped below nv;
    rep: (w2r, w2sr), rank r + 1's experts for exec slots >= EL (ring1))."""
    r = lane % 16
    g = lane // 16
    task = ok.select(task, fx.Int32(0))
    u = task >> 8
    j = task & 255
    e = uniform(fx.ptr_load(etab + (u if nv is None else fx.min(u, nv - 1))))
    if const_expr(rep):
        isr = e >= EL
        w2 = isr.select(rep[0], w2)
        w2s = isr.select(rep[1], w2s)
        e = isr.select(e - EL, e)
    rbase = e * DM + j * 16
    ops = []
    for i in range_constexpr(2):
        c = 2 * wave + i
        ops += mx_chunk(ok, w2, w2s, rbase, INTER, c, lane, g, r, W2_BYTES, W2S_BYTES)
    # the epilogue's w_post pair (rows 16j + 2 (lane % 8), +1): loaded with the weights,
    # not in the epilogue, where it would wait behind the whole prefetch queue
    ops.append(ld_i32_if(ok, w_post, 8 * j + lane % 8, DM * 2))
    return ops


@traced
def task_ring(load, compute, q, task, it, end, unr, *args):
    """Tasks task .. end - 1: compute(q[0], task, it, *args) with the next len(q) tasks' loads
    (load(task)) in flight. `unr` (len(q) = 2): three tasks an iteration in fixed slots (q[0],
    q[1], qc): two tasks' loads stay in flight during each compute, no rotation copy waits for its
    data (the tail: the second loop)."""
    if const_expr(unr):
        while task + 2 < end:
            qc = load(task + 2)
            compute(q[0], task, it, *args)
            qa = load(task + 3)
            compute(q[1], task + 1, it + 1, *args)
            qb = load(task + 4)
            compute(qc, task + 2, it + 2, *args)
            q = [qa, qb]
            task = task + 3
            it = it + 3
    while task < end:
        nxt = load(task + len(q))
        compute(q[0], task, it, *args)
        q = q[1:] + [nxt]
        task = task + 1
        it = it + 1
    return q, task, it


@traced
def task_ring_pf(load, compute, q, task, it, end, *args):
    """task_ring (no unrolled ring) with the next loads issued inside compute, after
    its MFMAs and before its epilogue's stores: compute(ops, task, it, pf, *args)
    calls pf() once and returns the ops. With no store counter, a weight wait
    retires every store issued before those weights, so the stores go after them."""
    while task < end:
        nxt = compute(q[0], task, it, partial(load, task + len(q)), *args)
        q = q[1:] + [nxt]
        task = task + 1
        it = it + 1
    return q, task, it


REGION_IDS.update({"orr": 24, "mrr": 25, "ssa4p": 26, "rtab": 27, "zx": 28})
REGION_IDS.update({"op": 13, "xf": 16, "xnf": 17, "qx": 18, "ssg4": 21})


@dataclass(frozen=True, slots=True)
class Build:
    S: int = 8  # rows (8 or 16)
    next_rope: bool = True  # the next layer has RoPE (SWA) or not (full, NoPE)
    attn: str = ""  # this layer's verify attention fused at the head ("swa" / "full"); "" = run before the launch
    # e4m3 qkvg / pooler / unpooler rows with fp32 row scales (fp8_per_channel), read W8A16
    fp8: bool = False
    kv_fp8: bool = False  # e4m3 KV cache (insert and fused attention); else bf16
    # per-step placement of some of rank r + 1's used experts onto rank r, from
    # copies of rank r + 1's experts (EP ring1)
    ring1: int = 0
    # row-major bf16 expert weights [E, 2 INTER, DM] / [E, DM, INTER] (no scales): their row
    # stride in elements; 0: MXFP4
    bf16_row: int = 0
    # the model's last layer: ends at the FFN boundary (stream_out), no next norm and QKV
    last: bool = False


def _lay(items):
    out, off = {}, 0
    for name, n in items:
        off = (off + 255) // 256 * 256
        out[name] = (off, n)
        off += n
    return out, (off + 4095) // 4096 * 4096


def scratch_layout(S, world=W):
    """This rank's scratch regions. ss, ss1, ss2g, ssa1 and ssa2 are unused; they keep the
    offsets of the regions after them."""
    assert world == W, world
    P = S * TOPK
    return _lay(
        [
            ("px", NG * KQ * 64 * S * 8),  # [group][K part][row < RT <= 64][t]
            ("a", P * (INTER // 2) * 8),
            ("z", P * (DM // 2) * 8),
            ("ss", P * 256 * 8),
            ("ss2", P * 256 * 8),
            ("py", 512 * 16 * S * 8),  # post-proj K-part partials
            ("ss1", (S * BLOCKS + S) * 8),
            ("ss2g", (S * BLOCKS + S) * 8),
            ("route", P * 8),
            ("xin", S * HID * 2),  # ffn_in (bf16 plain), CTA b's 32 columns each
            ("xf", BLOCKS * 8),  # its flags
            ("smid", S * HID * 4),  # stream after the attention residual (fp32 plain)
            ("ssa1", (S * BLOCKS + S) * 8),
            ("ssa2", (S * BLOCKS + S) * 8),
            # QKV's folded inputs (bf16 plain): P = w_in a and Q = w_in b z (stage G)
            ("xn", S * HID * 2),
            ("xnf", BLOCKS * 8),
            # G: 4 norm partials [t][CTA][4], then (r1, r2)[t]
            ("ssg4", (4 * S * BLOCKS + 2 * S) * 8),
            # qkvg K-eighth partials [group][src][tile row][t]
            ("qx", 32 * 8 * NQT * 16 * S * 8),
            ("xn2", S * HID * 2),
            # 16 rows: the router CTAs' rid / rw, [rid P][rw P]
            ("rtab", 2 * P * 8),
        ]
    )


def peer_layout(S, world=W):
    """Every rank's peer buffer (IPC-shared), [parity] first."""
    assert world == W, world
    return _lay(
        [
            ("logit", 2 * E * S * 8),  # [par][e][t] tagged
            ("hraw", 2 * S * DM * 2),  # [par][t][col] bf16 plain
            ("hf", 2 * W * BLOCKS * 8),  # [par][src][CTA] tagged flags
            ("moep", 2 * W * S * (DM // 2) * 8),  # [par][src][t][pair] tagged
            ("y", 2 * S * (HID // 2) * 8),  # [par][t][pair] tagged
            # o_proj partials [par][src][t][pair] tagged
            ("op", 2 * W * S * (HID // 2) * 8),
            # the owner's reduced o_proj [par][t][pair] tagged (all-gather)
            ("orr", 2 * S * (HID // 2) * 8),
            # the owner's reduced EP sum [par][t][pair] tagged (all-gather)
            ("mrr", 2 * S * (DM // 2) * 8),
            # the AB owners' norm partials [par][t][CTA][4] tagged (all-gather)
            ("ssa4p", 2 * 4 * S * BLOCKS * 8),
            # in-stream combine: every pick's z rows [par][pick][pair] and its CTAs' ss partials
            # [par][pick][slot], pushed by the rank that runs the pick's expert during its down loop
            ("zx", 2 * S * TOPK * (DM // 2) * 8 if S == 16 else 0),
            ("ssx", 2 * S * TOPK * 256 * 8 if S == 16 else 0),
        ]
    )


_BUILDS = {}


def attn_options(S, attn):
    """attn_frag.make options of an S-row build's fused attention (attn = "swa" / "full")."""
    return dict(
        if_flag=False,  # the merged rows are read through their P_AO pairs only
        merge_top=True,
        bal=attn == "full" and S // 8 == 2,
        gate_eps=PRE_EPS,
        rec=attn == "swa",
        # one request only
        tagged=attn == "swa" and S == 8,
    )


def build(key: Build):
    if key in _BUILDS:
        return _BUILDS[key]
    # FlyDSL keys its disk cache on sources + *scalar* closure values; the Build
    # dataclass is not a scalar, so every knob read as key.x would share one binary.
    # Referencing this string from the launcher puts the whole key into the cache key.
    _KEYSTR = repr(key)
    S = key.S
    assert S in (8, 16), S
    XQROW = XQ + XPAD
    CA = XQ // KCH // WAVES  # stage-A pre-proj chunks a wave
    CO = OK_K // KCH // WAVES  # o_proj chunks a wave
    QPF = 4  # qkvg tiles issued before stage G (of NQT)
    P = S * TOPK
    RROUNDS = (S + WAVES - 1) // WAVES
    lay, _ = scratch_layout(S)
    play, _ = peer_layout(S)
    PF_GU = 2 if S == 8 else 1  # gate_up tasks in flight
    # 8 rows build without LLVM's IR load/store vectorizer (see the launcher), so
    # the LDS reads it would merge are written as vectors where they matter
    NO_LSV = S == 8
    # 16 rows: CTAs ER_CTA .. ER_CTA + ER_NR - 1 route (one token a wave) and publish the
    # table; every CTA issues its h_raw loads before it waits for the table
    ER = S == 16
    # Any ER_NR CTAs can route; these sit past the SWA fragment's split CTAs.
    ER_CTA, ER_NR = 200, S // WAVES
    assert ER_CTA + ER_NR <= BLOCKS
    ER_SLEEP = 127  # s_sleep between h_raw flag re-polls while the routers work
    PF_DN = 2  # down tasks in flight
    # 16 rows: the down loops push every pick's z rows and ss partials to every rank, and each
    # rank combines whole rows locally (no reduce-scatter / all-gather round after the experts).
    # The per-expert CTA counts the combine needs come from the expert placement plan (EP ring1's,
    # or the plain one: every expert on its owner).
    INSTREAM = S == 16
    PLAN = bool(key.ring1) or INSTREAM  # the placement plan runs (emap, enc)
    # 8 rows: no ffn_in round. Stage A's K-part CTAs poll their slice's orr pairs and the
    # tokens' 64 ssa4p producers themselves and build x (AB's arithmetic, bitwise); AB keeps
    # only the owners; the mid stream of the CTA's stage-G columns stays in LDS.
    NB = S == 8

    @fx.struct
    class MidLds:  # NB: the mid stream of this CTA's stage-G cells [t][32 columns]
        s: fx.Array[fx.Float32, S * 32, 16]

    # gate_up: the two 16-row halves of a task in separate MFMA passes
    GUSPLIT = S == 16
    WBF = key.bf16_row > 0
    LAST = key.last
    assert not WBF or (key.bf16_row >= DM and key.bf16_row % 64 == 0), key.bf16_row
    # bf16 experts: a task's weights are 4 times an MXFP4 task's, too many registers for whole
    # tasks in flight, so a wave reads and multiplies them in K steps (256 K a tile), one
    # task's steps in registers. The first gate_up step loads during the h norm.
    GSTEPS = 4 if GUSPLIT else 2  # K steps of a gate_up task a wave
    DSTEPS = 2  # of a down task
    BF13_BYTES = EL * 2 * INTER * key.bf16_row * 2
    BF2_BYTES = EL * DM * key.bf16_row * 2
    W13_BYTES = EL * 2 * INTER * (DM // 2)
    W13S_BYTES = EL * 2 * INTER * (DM // 32)
    # stage A: a KQ-CTA group (K parts) covers RT pre-proj rows and EG router experts
    RS_PRE = DM // W
    RT = RS_PRE // NG  # 512 / 32 = 16
    NT_A = RT // 16  # MFMA tiles a CTA
    EG = (E // W) // NG  # router experts a group
    TPE = THREADS // EG  # threads an expert
    KPT = XQ // TPE  # router K a thread
    assert (NT_A, EG, KPT) == (1, 1, 2), (NT_A, EG, KPT)
    # stage F: post_expert_proj rows RS_POST a rank, 16-row tiles
    RS_POST = HID // W
    NTL = RS_POST // 16
    TPC = 1  # tiles a CTA
    KSP = BLOCKS // NTL  # K split of a tile
    assert KSP == 4, KSP
    KR = DM // KSP  # K a CTA reads
    CPW = KR // KCH // WAVES  # chunks a wave a tile
    MROW = KR + XPAD
    tag_par = lambda tag: tag & 1
    RING1 = key.ring1
    XEL = 2 * EL if RING1 else EL  # exec slots: own experts, then rank r + 1's copies

    @fx.struct
    class RouteLds:
        rid: fx.Array[fx.Int32, S * TOPK, 16]
        rw: fx.Array[fx.Float32, S * TOPK, 16]
        uexp: fx.Array[fx.Int32, EL, 16]
        kof: fx.Array[fx.Int32, EL * S, 16]
        nu: fx.Array[fx.Int32, 4, 16]
        sel: fx.Array[fx.Int32, max(S * TOPK * 3, EL), 16]
        plist: fx.Array[fx.Int32, P, 16]
        pidx: fx.Array[fx.Int32, P, 16]
        np_: fx.Array[fx.Int32, 4, 16]
        rstd: fx.Array[fx.Float32, P, 16]
        uslot: fx.Array[fx.Int32, EL, 16]
        unused: fx.Array[fx.Int32, 3 * E, 16]  # keeps the tuned LDS offsets
        ssacc: fx.Array[fx.Float32, 2 * S, 16]
        upk: fx.Array[fx.Int32, 2 * S, 16]
        upn: fx.Array[fx.Int32, 4, 16]
        tok: fx.Array[fx.Float32, WAVES * S + 8, 16]
        rs: fx.Array[fx.Float32, 2 * S + 32, 16]

    if PLAN:
        # emap (global expert -> exec slot) and the 2 EL uslot carved out of the
        # unused words (the tuned LDS offsets stay)
        @fx.struct
        class RouteLds:
            rid: fx.Array[fx.Int32, S * TOPK, 16]
            rw: fx.Array[fx.Float32, S * TOPK, 16]
            uexp: fx.Array[fx.Int32, EL, 16]
            kof: fx.Array[fx.Int32, EL * S, 16]
            nu: fx.Array[fx.Int32, 4, 16]
            sel: fx.Array[fx.Int32, max(S * TOPK * 3, EL), 16]
            plist: fx.Array[fx.Int32, P, 16]
            pidx: fx.Array[fx.Int32, P, 16]
            np_: fx.Array[fx.Int32, 4, 16]
            rstd: fx.Array[fx.Float32, P, 16]
            uslot: fx.Array[fx.Int32, EL, 16]
            uslot2: fx.Array[fx.Int32, 2 * EL, 16]
            emap: fx.Array[fx.Int32, E, 16]
            enc: fx.Array[
                fx.Int32, E, 16
            ]  # CTAs that ran expert e's down tasks (in-stream combine)
            unused: fx.Array[fx.Int32, 3 * E - 2 * EL - 2 * E, 16]
            ssacc: fx.Array[fx.Float32, 2 * S, 16]
            upk: fx.Array[fx.Int32, 2 * S, 16]
            upn: fx.Array[fx.Int32, 4, 16]
            tok: fx.Array[fx.Float32, WAVES * S + 8, 16]
            rs: fx.Array[fx.Float32, 2 * S + 32, 16]

    @fx.struct
    class StageA:
        x: fx.Array[fx.Int32, S * XQROW // 2, 16]
        red: fx.Array[fx.Float32, WAVES * NT_A * 64 * 4, 16]

    @fx.struct
    class StageC:
        h: fx.Array[fx.Int32, S * HROW // 2, 16]
        red: fx.Array[fx.Float32, 2 * (1 if GUSPLIT else 2) * WAVES * 64 * 4, 16]

    @fx.struct
    class StageD:
        a: fx.Array[fx.Int32, S * AROW // 2, 16]
        red: fx.Array[fx.Float32, 2 * WAVES * 64 * 4, 16]
        zst: fx.Array[
            fx.Int32, 2 * S * 8, 16
        ]  # in-stream combine: staged z pairs [parity][n][rp]
        ptab: fx.Array[
            fx.Int32, 2 * W, 16
        ]  # wave w's peer (rank + w) % W, as two halves

    @fx.struct
    class StageE:
        z: fx.Array[fx.Float32, P * 16, 16]

    @fx.struct
    class StageF:
        mm: fx.Array[fx.Int32, S * MROW // 2, 16]
        red: fx.Array[fx.Float32, WAVES * TPC * 64 * 4, 16]

    YROW = OK_K + XPAD
    XQ8 = HID // 8  # qkvg K eighth
    assert CA >= 1 and CO >= 1 and NQT * 32 * 16 >= QKVG_ROWS
    X8ROW = XQ8 + XPAD

    @fx.struct
    class StageO:
        y: fx.Array[fx.Int32, S * YROW // 2, 16]
        red: fx.Array[fx.Float32, WAVES * 2 * 64 * 4, 16]

    @fx.struct
    class StageQ:
        xq: fx.Array[fx.Int32, S * X8ROW // 2, 16]
        red: fx.Array[fx.Float32, WAVES * NQT * 64 * 4, 16]
        own: fx.Array[fx.Float32, NQT * 2 * S, 16]

    FA = None
    if key.attn:  # the fused attention fragment (attn_frag.py)
        from . import attn_frag

        assert key.attn in ("swa", "full"), key
        FA = attn_frag.make(
            S // 8,
            key.attn == "swa",
            kv_fp8=key.kv_fp8,
            **attn_options(S, key.attn),
        )
        FaLds = FA.Lds
        # the fragment's source hash: the disk cache does not follow FA.run
        _KEYSTR = _KEYSTR + FA.key

    @fx.union
    class StageLds:
        o_: StageO
        q_: StageQ
        a_: StageA
        c_: StageC
        d_: StageD
        e_: StageE
        f_: StageF
        if FA is not None:
            fa_: FaLds

    @fx.struct
    class Reserved:  # 128 B at the LDS base, unused: keeps the tuned LDS offsets
        pad: fx.Array[fx.Int64, TL_POINTS, 16]

    UNR = S == 8  # gate_up / down task loops as a ring (unroll 3, fixed slots)

    @traced
    def tok_sums(vals, tok, lane, wave):
        """The wave sums of S per-lane token partials -> tok[wave][t], as one
        reduce-scatter (bitwise)."""
        rsv, rtok, rlow = reduce_scatter_all(vals, S, lane)
        if rlow:
            fx.ptr_store(rsv, tok + (wave * S + rtok))

    name = (
        f"muse_k3_s{S}_r{int(key.next_rope)}"
        + (f"_fa{key.attn}" if key.attn else "")
        + ("_f8" if key.fp8 else "")
        + (f"_ring{RING1}" if RING1 else "")
        + ("_bf16" if WBF else "")
        + ("_last" if LAST else "")
    )
    # e4m3 qkvg / pooler / unpooler (W8A16): f8_tile_load tiles, the B operand in the same
    # K permutation, row scales on each tile's partial before the cross-wave reduction.
    F8 = key.fp8
    WS = {}  # the row-scale pointers (kernel arguments of fp8 builds only)

    def wtile(w, ws, row16, ldk, k, lane):
        if F8:
            return f8_tile_load(w, row16, ldk, k, lane, WS[ws])
        return bf_tile_load(w, row16, ldk, k, lane)

    def wop(ops, qq, lane):
        if F8:
            return f8_mma_operand(ops, qq, lane)
        return bf_mma_operand(ops, qq, lane)

    CPRX = BLOCKS // W  # CTA blocks a rank owns (owner of block b = b // CPRX)

    # ------------------------------------------------------------ stage A (sharded)
    @traced
    def stage_a_x(peer, tag, health, tid, bid, lane, wave, k0, nx, nb):
        """NB: this CTA's x slice (S tokens x XQ columns from k0, 8-column units
        tid + THREADS i) from the orr pairs and the tokens' ssa4p producers, with
        stage_ab's arithmetic. (r1, r2) -> rs; the mid stream of the CTA's stage-G
        columns (32 bid .., inside this K part) -> mid."""
        stream_pre, alpha_a, beta_a, w_pffn, rsl, mid = nb
        par = tag_par(tag)
        NU = (nx + THREADS - 1) // THREADS
        assert nx == NU * THREADS and THREADS % (XQ // 8) == 0
        kp = k0 + (tid % (XQ // 8)) * 8  # a thread's units share their 8 columns
        tps = [(tid + THREADS * i) // (XQ // 8) for i in range(NU)]
        # data-independent inputs first
        pal = [ld_vec(alpha_a, kp + 4 * h, 4) for h in range(2)]
        pbe = [ld_vec(beta_a, kp + 4 * h, 4) for h in range(2)]
        pwf = ld_vec(w_pffn, kp // 2, 4)
        pst = [
            [ld_vec(stream_pre, tp * HID + kp + 4 * h, 4) for h in range(2)]
            for tp in tps
        ]
        pbase = peer + fx.Int64(play["ssa4p"][0])
        obase = peer + fx.Int64(play["orr"][0])
        # one wave waits for every producer's first sum pair (a token of each token
        # group) before the bulk poll, so the other waves do not spin on the bulk
        if wave == 0:
            mb_poll(
                tag,
                health,
                [
                    (pbase, ((par * S + NTG * gg) * NBLK + lane) * 4, 1)
                    for gg in range(S // NTG)
                ],
                REGION_IDS["ssa4p"],
                cm=CM_SYS,
            )
        gpu.barrier()
        specs = []
        TW = (S + WAVES - 1) // WAVES  # tokens a wave for (r1, r2)
        for j in range_constexpr(TW):
            i0 = ((par * S + wave + WAVES * j) * NBLK + lane) * 4
            specs += [(pbase, i0, 2), (pbase, i0 + 2, 2)]
        for tp in tps:
            oi = (par * S + tp) * (HID // 2) + kp // 2
            specs += [(obase, oi, 2), (obase, oi + 2, 2)]
        got = mb_poll(tag, health, specs, REGION_IDS["orr"], cm=CM_SYS)
        for j in range_constexpr(TW):
            r1_, r2_ = nsums(
                [
                    got[2 * j][0].bitcast(fx.Float32),
                    got[2 * j][1].bitcast(fx.Float32),
                    got[2 * j + 1][0].bitcast(fx.Float32),
                    got[2 * j + 1][1].bitcast(fx.Float32),
                ]
            )
            if lane == 0:
                tr = wave + WAVES * j
                fx.ptr_store(r1_, rsl + tr)
                fx.ptr_store(r2_, rsl + (S + tr))
        gpu.barrier()
        gc = kp - bid * 32  # this thread's columns among the CTA's stage-G columns
        ing = (gc >= 0) & (gc < 32)
        xv = []
        for i, tp in enumerate(tps):
            r1 = fx.ptr_load(rsl + tp)
            r2 = fx.ptr_load(rsl + (S + tp))
            xw = []
            sm = []
            for j in range_constexpr(4):
                h, q = j // 2, 2 * (j % 2)
                ow = got[2 * TW + 2 * i + h][j % 2]
                s2 = []
                for u, ov in ((0, bf_lo(ow)), (1, bf_hi(ow))):
                    a_ = pal[h][q + u].bitcast(fx.Float32) * pst[i][h][q + u].bitcast(
                        fx.Float32
                    )
                    s2.append(
                        a_ + pbe[h][q + u].bitcast(fx.Float32) * bf16_round(ov * r1)
                    )
                sm += s2
                xw.append(
                    bf16_pair(
                        (s2[0] * r2) * bf_lo(pwf[j]), (s2[1] * r2) * bf_hi(pwf[j])
                    )
                )
            xv.append(fx.Vector.from_elements(xw, fx.Int32))
            if ing:
                for h in range_constexpr(2):
                    fx.ptr_store(
                        fx.Vector.from_elements(sm[4 * h : 4 * h + 4], fx.Float32),
                        mid + (tp * 32 + gc + 4 * h),
                    )
        return xv

    @traced
    def stage_a(
        x,
        w_r,
        bias,
        w_pre,
        scratch,
        peer,
        pl,
        tag,
        health,
        tid,
        bid,
        lane,
        wave,
        rank,
        xl,
        red,
        tok,
        nb=None,
    ):
        """CTA b = (group rb = b % NG, K part kq = b / NG): router experts EG rb .. and
        pre-proj rows RT rb .. of this rank's shard over K part kq. A group's CTAs are NG
        apart, so with workgroups dispatched round-robin over the XCDs they share one XCD
        (and its L2) for the px exchange."""
        tid = fresh(tid)  # no cross-stage CSE of tid-derived offsets (S=16 spills)
        lane = fresh(lane)
        g = lane // 16
        kq = bid // NG
        rb = bid % NG
        k0 = kq * XQ
        par = tag_par(tag)
        nx = S * XQ // 8
        # weights first (data independent), then the ffn_in quarter's 64 flags, then x
        ei = tid // TPE
        kr = (tid % TPE) * KPT
        wr = ld_vec(w_r, (EG * rb + ei) * HID + k0 + kr, 2)  # KPT = 2 router weights
        bias_v = [ld_f32(bias, lane + 64 * i) for i in range(4)]
        wp = []
        for nt in range_constexpr(NT_A):
            for ci in range_constexpr(CA):
                c = wave + WAVES * ci
                wp.append(
                    wtile(w_pre, "pre", rb * RT + nt * 16, HID, k0 + c * KCH, lane)
                )
        if const_expr(NB):
            xv = stage_a_x(peer, tag, health, tid, bid, lane, wave, k0, nx, nb)
        else:
            if tid < BLOCKS // KQ:  # the CTAs owning this K part's columns (32 a CTA)
                mb_poll(
                    tag,
                    health,
                    [(scratch + fx.Int64(lay["xf"][0]), kq * (BLOCKS // KQ) + tid, 1)],
                    REGION_IDS["xf"],
                )
            gpu.barrier()
            xv = []
            for i in range_constexpr((nx + THREADS - 1) // THREADS):
                e = fx.min(tid + THREADS * i, nx - 1)
                t = e // (XQ // 8)
                kk = (e % (XQ // 8)) * 8
                xv.append(
                    ld_vec(
                        scratch + fx.Int64(lay["xin"][0]),
                        (t * HID + k0 + kk) // 2,
                        4,
                        CM_DEV,
                    )
                )
        for i in range_constexpr((nx + THREADS - 1) // THREADS):
            e = tid + THREADS * i
            if e < nx:
                t = e // (XQ // 8)
                kk = (e % (XQ // 8)) * 8
                fx.ptr_store(xv[i], xl + (t * XQROW + kk) // 2)
        gpu.barrier()
        wf = [wr[0].bitcast(fx.Float32), wr[1].bitcast(fx.Float32)]
        prs = []
        for t in range_constexpr(S):
            pr = fx.Float32(0.0)
            xw1 = fx.ptr_load(xl + (t * XQROW + kr) // 2)
            pr = pr + bf_lo(xw1) * wf[0]
            pr = pr + bf_hi(xw1) * wf[1]
            prs.append(pr)
        tok_sums(prs, tok, lane, wave)
        gpu.barrier()
        if tid < EG * S:
            e2 = tid // S
            t = tid % S
            v = fx.Float32(0.0)
            for w in range_constexpr(WAVES // EG):
                v = v + fx.ptr_load(tok + ((e2 * (WAVES // EG) + w) * S + t))
            # the router partial goes to the group's K part 0 (px row RT + e2)
            mb_put(
                tag,
                scratch + fx.Int64(lay["px"][0]),
                ((rb * KQ + kq) * 64 + RT + e2) * S + t,
                v,
            )
        # K part 0: the router partials of the KQ parts in order -> every rank's logits,
        # one contiguous [e][t] run a group; ahead of its pooler MFMAs, so the remote
        # stores drain under them instead of in front of the h_raw poll
        if (tid < EG * S) & (kq == 0):
            le2 = tid // S
            lt = tid % S
            lspecs = [
                (
                    scratch + fx.Int64(lay["px"][0]),
                    ((rb * KQ + src) * 64 + RT + le2) * S + lt,
                    1,
                )
                for src in range(KQ)
            ]
            lgot = mb_poll(tag, health, lspecs, REGION_IDS["px"])
            lsum = lgot[0][0].bitcast(fx.Float32)
            for src in range_constexpr(1, KQ):
                lsum = lsum + lgot[src][0].bitcast(fx.Float32)
            lidx = (par * E + rank * (E // W) + EG * rb + le2) * S + lt
            for pb in pl:
                mb_put_sys(tag, pb + fx.Int64(play["logit"][0]), lidx, lsum)
        accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(NT_A)]
        t = fx.min(lane % 16, S - 1)
        for nt in range_constexpr(NT_A):
            for ci in range_constexpr(CA):
                c = wave + WAVES * ci
                for qq in range_constexpr(4):
                    if const_expr(F8):
                        kk = c * KCH + kofs(g, qq)
                    else:
                        kk = c * KCH + 8 * g + 32 * qq
                    b = fx.Vector(
                        fx.ptr_load(
                            xl + (t * XQROW + kk) // 2,
                            result_type=fx.Vector.make_type(4, fx.Int32),
                        )
                    ).bitcast(fx.BFloat16)
                    accs[nt] = mfma_bf16(
                        wop(wp[nt * CA + ci], qq, lane).bitcast(fx.BFloat16),
                        b,
                        accs[nt],
                    )
        for nt in range_constexpr(NT_A):
            acc = row_scale(accs[nt], wp[nt * CA], F8)
            fx.ptr_store(acc, red + ((wave * NT_A + nt) * 64 + lane) * 4)
        gpu.barrier()
        # thread (row pair rp, token tt) over the group's RT rows: this K part's partial.
        # K part 0 owns the group's rows; consecutive lanes hold consecutive row pairs, so
        # its h_raw push is one contiguous run a token and rank
        rp = tid % (RT // 2)
        tt = (tid // (RT // 2)) % S
        mine0 = fx.Float32(0.0)
        mine1 = fx.Float32(0.0)
        if tid < (RT // 2) * S:
            v = []
            for h2 in range_constexpr(2):
                rr = 2 * rp + h2
                s_ = fx.Float32(0.0)
                for w in range_constexpr(WAVES):
                    s_ = s_ + fx.ptr_load(
                        red
                        + (
                            ((w * NT_A + rr // 16) * 64 + 16 * ((rr % 16) // 4) + tt)
                            * 4
                            + rr % 4
                        )
                    )
                v.append(s_)
            mine0 = v[0]
            mine1 = v[1]
            if kq != 0:
                for h2 in range_constexpr(2):
                    mb_put(
                        tag,
                        scratch + fx.Int64(lay["px"][0]),
                        ((rb * KQ + kq) * 64 + 2 * rp + h2) * S + tt,
                        v[h2],
                    )
        gpu.barrier()
        # K part 0: the KQ parts in order -> bf16 h_raw -> every rank's HRAW
        if (tid < (RT // 2) * S) & (kq == 0):
            specs = []
            for src in range_constexpr(1, KQ):
                for h2 in range_constexpr(2):
                    specs.append(
                        (
                            scratch + fx.Int64(lay["px"][0]),
                            ((rb * KQ + src) * 64 + 2 * rp + h2) * S + tt,
                            1,
                        )
                    )
            got = mb_poll(tag, health, specs, REGION_IDS["px"])
            tot = []
            for h2 in range_constexpr(2):
                s_ = fx.Float32(0.0) + (mine0 if h2 == 0 else mine1)
                for src in range_constexpr(1, KQ):
                    s_ = s_ + got[2 * (src - 1) + h2][0].bitcast(fx.Float32)
                tot.append(s_)
            col = (rank * RS_PRE) + rb * RT + 2 * rp
            hw = bf16_pair(tot[0], tot[1])
            idx = (par * S * DM + tt * DM + col) // 2
            for pb in pl:
                bo.buffer_store(
                    hw, rsrc(pb + fx.Int64(play["hraw"][0])), idx, cache_modifier=CM_SYS
                )
        # only the K part 0 CTAs (the h_raw writers) drain and set their hf flag; the
        # others go straight on
        if kq == 0:
            rocdl.s_waitcnt(vmcnt=0, expcnt=0, lgkmcnt=0)
        gpu.barrier()
        if (tid == 0) & (kq == 0):
            fidx = (par * W + rank) * BLOCKS + bid
            for pb in pl:
                mb_put_sys(tag, pb + fx.Int64(play["hf"][0]), fidx, fx.Int32(1))
        return bias_v

    @traced
    def route_poll(peer, tag, health, lane, wave, ok=None):
        """This wave's tokens' 256 logits from the local peer buffer (summed over the K
        parts by each group's K part 0). `ok` false: nothing is loaded (zeros)."""
        par = tag_par(tag)
        specs = [
            (
                peer + fx.Int64(play["logit"][0]),
                (par * E + lane + 64 * i) * S + fx.min(wave + WAVES * rr, S - 1),
                1,
            )
            for rr in range(RROUNDS)
            for i in range(4)
        ]
        oks = None if ok is None else [ok] * len(specs)
        got = mb_poll(tag, health, specs, REGION_IDS["logit"], oks=oks, cm=CM_SYS)
        return [[got[rr * 4 + i][0] for i in range(4)] for rr in range(RROUNDS)]

    @traced
    def h_wait_issue(peer, w_pren, tag, health, tid, rank, sleep=1):
        """Every producing rank's HRAW flags, then this thread's h_raw (cols kk .. kk+8
        of every token) from the local peer buffer and its w_pre values."""
        par = tag_par(tag)
        NSRC = W
        # the flags of the K part 0 CTAs (bid < NG) only
        NFLG = NG
        nf = NSRC * NFLG
        specs, oks = [], []
        for i in range_constexpr((nf + THREADS - 1) // THREADS):
            f = fx.min(tid + THREADS * i, nf - 1)
            src = f // NFLG
            specs.append(
                (
                    peer + fx.Int64(play["hf"][0]),
                    (par * W + src) * BLOCKS + f % NFLG,
                    1,
                )
            )
            oks.append((tid + THREADS * i) < nf)
        mb_poll(tag, health, specs, REGION_IDS["hf"], oks=oks, cm=CM_SYS, sleep=sleep)
        gpu.barrier()
        kk = (tid % (DM // 8)) * 8
        wv = ld_vec(w_pren, kk // 2, 4)
        hv = []
        for t in range_constexpr(S):
            hv.append(
                ld_vec(
                    peer + fx.Int64(play["hraw"][0]),
                    (par * S * DM + t * DM + kk) // 2,
                    4,
                    CM_SYS,
                )
            )
        return hv, wv

    @traced
    def stage_route(
        scratch, bias_v, lgs_r, tag, health, rank, tid, lane, wave, rt, bid
    ):
        """Every token's routing (wave w: tokens w, w + 8, ...), then the local union.
        ER: the routers' table instead (a router keeps its own tokens' entries)."""
        if const_expr(PLAN):  # noqa: SIM102 (trace-time branch)
            if tid < E:
                fx.ptr_store(fx.Int32(0), rt["emap"] + tid)
        if const_expr(ER):
            if tid < 2 * P:
                pq = tid % P
                other = (bid < ER_CTA) | (bid >= ER_CTA + ER_NR)
                other = other | (pq // (WAVES * TOPK) != bid - ER_CTA)
                got = mb_poll(
                    tag,
                    health,
                    [(scratch + fx.Int64(lay["rtab"][0]), tid, 1)],
                    REGION_IDS["rtab"],
                    oks=[other],
                )
                if other:
                    if tid < P:
                        fx.ptr_store(got[0][0], rt["rid"] + tid)
                    else:
                        fx.ptr_store(got[0][0].bitcast(fx.Float32), rt["rw"] + pq)
        elif const_expr(S <= WAVES):
            if wave < S:
                route_token_reg([wave], bias_v, [lgs_r[0]], tid, lane, rt)
        else:
            # S a multiple of 8: wave w routes tokens w, w + 8, .. interleaved
            route_token_reg(
                [wave + WAVES * rr for rr in range(RROUNDS)],
                bias_v,
                lgs_r,
                tid,
                lane,
                rt,
            )
        gpu.barrier()
        # the union U of local experts (sorted), kof[u][t]; picks list
        e0 = rank * EL
        # parallel: picks flag their experts, a scan numbers U, picks scatter kof
        for ii in range_constexpr((EL * S + THREADS - 1) // THREADS):
            ix = tid + THREADS * ii
            if ix < EL * S:
                fx.ptr_store(fx.Int32(-1), rt["kof"] + ix)
        if tid < XEL:
            fx.ptr_store(fx.Int32(0), rt["sel"] + tid)
        if const_expr(PLAN):  # noqa: SIM102 (trace-time branch)
            if tid < P:
                fx.ptr_store(fx.Int32(1), rt["emap"] + fx.ptr_load(rt["rid"] + tid))
        gpu.barrier()
        if const_expr(PLAN):
            ring1_plan(rt, rank, lane, wave)
            gpu.barrier()
        for ii in range_constexpr((P + THREADS - 1) // THREADS):
            pq = tid + THREADS * ii
            if pq < P:
                eid = xslot(rt, fx.ptr_load(rt["rid"] + pq), e0)
                if eid >= 0:
                    fx.ptr_store(fx.Int32(1), rt["sel"] + eid)
        gpu.barrier()
        if wave == 0:
            ucarry = fx.Int32(0)
            for hh in range_constexpr((XEL + 63) // 64):
                el_ = lane + 64 * hh
                f = fx.ptr_load(rt["sel"] + fx.min(el_, XEL - 1))
                f = (el_ < XEL).select(f, fx.Int32(0))
                incl = wave_incl_scan(f, lane) + ucarry
                slot = incl - f
                if f != 0:
                    fx.ptr_store(el_, rt["uexp"] + slot)
                if el_ < XEL:
                    fx.ptr_store(slot, rt["uslot"] + el_)
                ucarry = readlane(incl, 63)
            if lane == 63:
                fx.ptr_store(ucarry, rt["nu"] + 0)
        if wave == 1:
            # local picks p = t*8 + k in (t, k) order (lane p, then p + 64, ...)
            carry = fx.Int32(0)
            for hh in range_constexpr((P + 63) // 64):
                pl_ = lane + 64 * hh
                pp = fx.min(pl_, P - 1)
                eid = xslot(rt, fx.ptr_load(rt["rid"] + pp), e0)
                loc = ((eid >= 0) & (pl_ < P)).select(fx.Int32(1), fx.Int32(0))
                incl = wave_incl_scan(loc, lane) + carry
                if loc != 0:
                    fx.ptr_store(pl_, rt["plist"] + (incl - loc))
                if pl_ < P:
                    fx.ptr_store(incl - loc, rt["pidx"] + pp)
                carry = readlane(incl, 63)
            if lane == 63:
                fx.ptr_store(carry, rt["np_"] + 0)
        gpu.barrier()
        for ii in range_constexpr((P + THREADS - 1) // THREADS):
            pq = tid + THREADS * ii
            if pq < P:
                eid = xslot(rt, fx.ptr_load(rt["rid"] + pq), e0)
                if eid >= 0:
                    slot = fx.ptr_load(rt["uslot"] + eid)
                    fx.ptr_store(
                        fx.Int32(pq % TOPK), rt["kof"] + (slot * S + pq // TOPK)
                    )
        gpu.barrier()

    def slot_of(e, e0):
        """Local slot of global expert e on this rank (-1: not computed here)."""
        el_ = e - e0
        return ((el_ >= 0) & (el_ < EL)).select(el_, fx.Int32(-1))

    def xslot(rt, e, e0):
        """Exec slot of global expert e on this rank (ring1: the plan's map)."""
        if const_expr(RING1):
            return fx.ptr_load(rt["emap"] + e)
        return slot_of(e, e0)

    def h_need(rt, t0, t1, lane):
        """Bit t (t < S): token t picks expert slot t0 >> 8 or (t1 - 1) >> 8, the only
        slots of this CTA's gate_up tasks, so only its h row feeds a stored column.
        One uniform word (a per-wave ballot); 0 when this rank has no local picks."""
        u0 = t0 >> 8
        u1 = fx.max((t1 - 1) >> 8, u0)
        tt = fx.min(lane, S - 1)
        k0 = fx.ptr_load(rt["kof"] + (u0 * S + tt))
        k1 = fx.ptr_load(rt["kof"] + (u1 * S + tt))
        return uniform(fx.Int32(ballot((lane < S) & ((k0 >= 0) | (k1 >= 0)))))

    @traced
    def ring1_plan(rt, rank, lane, wave):
        """Emap holds the routed experts' 0 / 1 flags (lane l: experts 4 l .. 4 l + 3,
        so lanes 8 r .. 8 r + 7 are rank r's). From them: every rank's count n_r, the
        plan (rank r runs y_r of rank r + 1's used experts, the highest-indexed ones:
        the smallest max load, then the smallest y_7; none: y = 0) and this rank's
        exec map emap[e] = e - EL r (own, kept), EL + e - EL (r + 1) (a copy it
        runs) or -1. A function of rid only: identical on every CTA and rank. Without
        ring1 every y is 0 (the plain placement; the in-stream combine's counts)."""
        if wave == 0:
            f = [fx.ptr_load(rt["emap"] + (4 * lane + k)) for k in range(4)]
            incl = wave_incl_scan(f[0] + f[1] + f[2] + f[3], lane)
            after = bpermute(incl, lane | 7) - incl
            n = [readlane(incl, 7)]
            for r in range_constexpr(1, W):
                n.append(readlane(incl, 8 * r + 7) - readlane(incl, 8 * r - 1))
            tot, mx = n[0], n[0]
            for r in range_constexpr(1, W):
                tot = tot + n[r]
                mx = fx.max(mx, n[r])
            lo = (tot + (W - 1)) >> 3
            m_ = lo + (lane >> 4)
            t_ = lane & 15
            ok = (t_ <= n[0]) & (m_ < mx)
            yv = t_
            for r in range_constexpr(W - 2, -1, -1):
                yv = fx.max(n[r + 1] + yv - m_, 0)
                ok = ok & (yv <= n[r + 1])
            ok = ok & ((n[0] - t_ + yv) <= m_)
            if const_expr(not RING1):
                ok = t_ < 0
            won = ballot(ok)
            has = won != fx.Int64(0)
            win = popcount(won ^ (won - fx.Int64(1))) - 1
            ms = has.select(lo + (win >> 4), mx)
            ys = [has.select(win & 15, fx.Int32(0))]
            for r in range_constexpr(W - 2, -1, -1):
                ys.insert(0, fx.max(n[r + 1] + ys[0] - ms, 0))
            o = lane >> 3
            mv = fx.Int32(0)
            for r in range_constexpr(W):
                mv = (o == r).select(ys[(r - 1) % W], mv)
            if const_expr(INSTREAM):
                # n and y of this lane's rank o and of o - 1 (the rank that runs o's moved experts)
                no_, yo, nm1, ym2 = n[0], ys[0], n[0], ys[0]
                for r in range_constexpr(W):
                    no_ = (o == r).select(n[r], no_)
                    yo = (o == r).select(ys[r], yo)
                    nm1 = (o == r).select(n[(r - 1) % W], nm1)
                    ym2 = (o == r).select(ys[(r - 2) % W], ym2)
            own = o == rank
            rgt = o == ((rank + 1) & (W - 1))
            hi_ = after
            for k in range_constexpr(3, -1, -1):
                used = f[k] != 0
                e = 4 * lane + k
                kept = own & used & (hi_ >= mv)
                taken = rgt & used & (hi_ < mv)
                v = kept.select(
                    e - EL * rank, taken.select(EL + e - EL * o, fx.Int32(-1))
                )
                fx.ptr_store(v, rt["emap"] + e)
                if const_expr(INSTREAM):
                    # e's exec slot u and the slot count nu on the rank that runs it -> the CTAs
                    # cf .. cf + nc - 1 that cover it there (the down loop's task split)
                    pos = no_ - 1 - hi_
                    kp = hi_ >= mv
                    u_ = kp.select(pos, (nm1 - ym2) + pos - (no_ - mv))
                    nu_ = kp.select(no_ - mv + yo, nm1 - ym2 + mv)
                    nu_ = fx.max(nu_, 1)
                    cf_ = (u_ * 256) // nu_
                    fx.ptr_store((u_ * 256 + 255) // nu_ - cf_ + 1, rt["enc"] + e)
                hi_ = hi_ + f[k]

    def gu_loads(w13, w13s, rt, task, lane, wave, ok, rep: tuple = ()):
        """Task (u, j)'s w13 operands for this wave: gate / up row groups x the
        wave's 2 chunks of 256 K: 2 dwordx4 + 1 scale dword each. `ok` false:
        zeros, no memory access (a lookahead past the CTA's last task).
        rep: (w13r, w13sr), rank r + 1's experts for exec slots >= EL (ring1)."""
        r = lane % 16
        g = lane // 16
        task = ok.select(task, fx.Int32(0))
        u = task >> 8
        j = task & 255
        e = uniform(fx.ptr_load(rt["uexp"] + u))
        if const_expr(rep):
            isr = e >= EL
            w13 = isr.select(rep[0], w13)
            w13s = isr.select(rep[1], w13s)
            e = isr.select(e - EL, e)
        ops = []
        if const_expr(GUSPLIT):
            # waves 0-3 the gate rows, 4-7 the up rows; wave w the chunks 4 (w % 4) + i
            rgs = [wave // 4]
            cs = [4 * (wave % 4) + i for i in range(4)]
        else:
            rgs = list(range(2))
            cs = [2 * wave + i for i in range(2)]
        for rg in rgs:
            rbase = e * (2 * INTER) + rg * INTER + j * 16
            for c in cs:
                ops += mx_chunk(
                    ok, w13, w13s, rbase, DM, c, lane, g, r, W13_BYTES, W13S_BYTES
                )
        return ops

    def bf_task(w, rep, rt, t1, task):
        """bf16 experts: (in range, weight base, local expert, row group) of task (u, j)."""
        ok = task < t1
        task = ok.select(task, fx.Int32(0))
        e = uniform(fx.ptr_load(rt["uexp"] + (task >> 8)))
        if const_expr(rep):
            isr = e >= EL
            w = isr.select(rep[0], w)
            e = isr.select(e - EL, e)
        return ok, w, e, task & 255

    def gu_step(lane, wave, info, i):
        """bf16 experts: K step i of the gate_up task `info` for this wave."""
        ok, w, e, j = info
        ops = []
        for rg in [wave // 4] if GUSPLIT else [0, 1]:
            c = 4 * (wave % 4) + i if GUSPLIT else 2 * wave + i
            rbase = e * (2 * INTER) + rg * INTER + j * 16
            ops += bf_chunk(ok, w, rbase, key.bf16_row, c, lane, BF13_BYTES)
        return ops

    def dn_step(w_post, lane, wave, info, i):
        """bf16 experts: K step i of the down task `info` for this wave; the last step carries
        the epilogue's w_post pair (dn_loads)."""
        ok, w, e, j = info
        rbase = e * DM + j * 16
        ops = bf_chunk(ok, w, rbase, key.bf16_row, 2 * wave + i, lane, BF2_BYTES)
        if i == DSTEPS - 1:
            ops.append(ld_i32_if(ok, w_post, 8 * j + lane % 8, DM * 2))
        return ops

    def bf_steps(step, ops, task, chunk0, bl, brow, lane, row0, tiles):
        """A task's K steps from the slots `ops` (`tiles` 16-row tiles a step, K chunks
        chunk0 ..); each slot is refilled with the next task's step as soon as its operands
        are used. Returns the tiles' partials and the slots."""
        info, step = step
        ops = list(ops)
        accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(tiles)]
        nxt = None
        for i in range(len(ops)):
            for h in range(tiles):
                accs[h] = bf_mma(
                    ops[i], 8 * h, bl, brow, lane, accs[h], chunk0 + i, S, row0
                )
            nxt = info(task + 1) if nxt is None else nxt
            ops[i] = step(nxt, i)
        return accs, ops

    @traced
    def load_h_norm(hv, wv, tid, lane, wave, hl, tok, need=None):
        """Rstd per token from the full h_raw, h = bf16(h_raw rstd w) -> LDS. `need`
        (h_need): only the token pairs with a needed token are normalized and stored;
        the other rows feed only gate_up columns that are never stored."""
        kk = (tid % (DM // 8)) * 8

        def tok_ss(h):
            ss = fx.Float32(0.0)
            for d in range_constexpr(4):
                lo = bf_lo(h[d])
                hi = bf_hi(h[d])
                ss = ss + lo * lo + hi * hi
            return ss

        def row_store(h, tot, t):
            rs = hw_rsq(tot * fx.Float32(1.0 / DM) + fx.Float32(PRE_EPS))
            outw = []
            for d in range_constexpr(4):
                a0 = bf_lo(h[d]) * rs * bf_lo(wv[d])
                a1 = bf_hi(h[d]) * rs * bf_hi(wv[d])
                outw.append(bf16_pair(a0, a1))
            fx.ptr_store(
                fx.Vector.from_elements(outw, fx.Int32), hl + (t * HROW + kk) // 2
            )

        def pair_needed(need, t):
            return (need & fx.Int32(3 << t)) != fx.Int32(0)

        # one branch per token pair, so the two tokens' math stays in one block (packed
        # FP32)
        sss = []
        for t in range_constexpr(0, S, 2):
            ss0 = fx.Float32(0.0)
            ss1 = fx.Float32(0.0)
            if const_expr(need is None):  # noqa: SIM114 (trace-time branch)
                ss0 = tok_ss(hv[t])
                ss1 = tok_ss(hv[t + 1])
            elif pair_needed(need, t):
                ss0 = tok_ss(hv[t])
                ss1 = tok_ss(hv[t + 1])
            sss += [ss0, ss1]
        tok_sums(sss, tok, lane, wave)
        gpu.barrier()
        if const_expr(need is not None):
            # re-derived so that no per-pair condition stays live across the barrier
            need = uniform(fresh(need))
        tots = []
        for t in range_constexpr(0, S, 2):
            # the wave partials of 4 tokens as one 16-byte read a wave (same
            # summation order per token)
            if const_expr(t % 4 == 0):
                tots = [fx.Float32(0.0) for _ in range(4)]
                for w in range_constexpr(WAVES):
                    v4 = fx.ptr_load(
                        tok + (w * S + t), fx.Vector.make_type(4, fx.Float32)
                    )
                    for j in range_constexpr(4):
                        tots[j] = tots[j] + v4[j]
            if const_expr(need is None):  # noqa: SIM114 (trace-time branch)
                row_store(hv[t], tots[t % 4], t)
                row_store(hv[t + 1], tots[t % 4 + 1], t + 1)
            elif pair_needed(need, t):
                row_store(hv[t], tots[t % 4], t)
                row_store(hv[t + 1], tots[t % 4 + 1], t + 1)
        gpu.barrier()

    @traced
    def gu_compute(
        ops, task, it, scratch, tag, rt, tid, lane, wave, hl, red, step=None
    ):
        if const_expr(WBF):
            c0 = 4 * (wave % 4) if GUSPLIT else 2 * wave
            accs, ops = bf_steps(
                step, ops, task, c0, hl, HROW, lane, 0, 1 if GUSPLIT else 2
            )
            par = (it & 1) * (len(accs) * WAVES * 64 * 4)
            for h in range_constexpr(len(accs)):
                fx.ptr_store(
                    accs[h], red + (par + h * WAVES * 64 * 4 + (wave * 64 + lane) * 4)
                )
        elif const_expr(GUSPLIT):
            acc = fx.Vector.filled(4, 0.0, fx.Float32)
            for i in range_constexpr(4):
                acc = fp4_mma(
                    ops, 3 * i, hl, HROW, lane, acc, 4 * (wave % 4) + i, task & 1, S
                )
            par = (it & 1) * (WAVES * 64 * 4)
            fx.ptr_store(acc, red + (par + (wave * 64 + lane) * 4))
        else:
            acc_g = fx.Vector.filled(4, 0.0, fx.Float32)
            acc_u = fx.Vector.filled(4, 0.0, fx.Float32)
            for i in range_constexpr(2):
                acc_g = fp4_mma(
                    ops, 3 * i, hl, HROW, lane, acc_g, 2 * wave + i, task & 1, S
                )
                acc_u = fp4_mma(
                    ops, 6 + 3 * i, hl, HROW, lane, acc_u, 2 * wave + i, task & 1, S
                )
            par = (it & 1) * (2 * WAVES * 64 * 4)
            fx.ptr_store(acc_g, red + (par + (wave * 64 + lane) * 4))
            fx.ptr_store(acc_u, red + (par + WAVES * 64 * 4 + (wave * 64 + lane) * 4))
        gpu.barrier()
        if tid < 8 * S:
            rp = tid % 8
            tt = tid // 8
            u = task >> 8
            j = task & 255
            k = fx.ptr_load(rt["kof"] + (u * S + tt))
            av = []
            for h2 in range_constexpr(2):
                rr = 2 * rp + h2
                gs = fx.Float32(0.0)
                us = fx.Float32(0.0)
                if const_expr(GUSPLIT):
                    for w in range_constexpr(4):
                        off = par + (w * 64 + 16 * (rr // 4) + tt) * 4 + rr % 4
                        gs = gs + fx.ptr_load(red + off)
                        us = us + fx.ptr_load(red + (off + 4 * 64 * 4))
                else:
                    for w in range_constexpr(WAVES):
                        off = par + (w * 64 + 16 * (rr // 4) + tt) * 4 + rr % 4
                        gs = gs + fx.ptr_load(red + off)
                        us = us + fx.ptr_load(red + (off + WAVES * 64 * 4))
                gb = bf16_round(gs)
                ub = bf16_round(us)
                sg = gb / (fx.Float32(1.0) + hw_exp2(gb * fx.Float32(-LOG2E)))
                if const_expr(not WBF):  # bf16 experts: silu stays fp32
                    sg = bf16_round(sg)
                av.append(sg * ub)
            if k >= 0:
                pick = tt * TOPK + k
                mb_put(
                    tag,
                    scratch + fx.Int64(lay["a"][0]),
                    pick * (INTER // 2) + j * 8 + rp,
                    bf16_pair(av[0], av[1]),
                )
        return ops

    @traced
    def dn_build_picks(rt, u0, u1, tid):
        """upk[h][n]: the picks (t*8 + k, token order) of expert slot u0 + h; upn[h]."""
        if tid < 2:
            u = fx.min(u0 + tid, EL - 1)
            vu = (tid == 0) | (u1 != u0)
            n = fx.Int32(0)
            for tt in range_constexpr(S):
                k = fx.ptr_load(rt["kof"] + (u * S + tt))
                ok = vu & (k >= 0)
                if ok:
                    fx.ptr_store(fx.Int32(tt * TOPK) + k, rt["upk"] + (tid * S + n))
                n = n + ok.select(fx.Int32(1), fx.Int32(0))
            fx.ptr_store(n, rt["upn"] + tid)
        gpu.barrier()

    @traced
    def load_ac(scratch, tag, health, rt, second, buf, tid):
        """Compact A: LDS row m = u0's pick m (m < n0), then u1's picks (when both fit
        in S rows); `second`: u1's picks from row 0 (the overflow reload)."""
        n0 = uniform(fx.ptr_load(rt["upn"] + 0))
        n1 = uniform(fx.ptr_load(rt["upn"] + 1))
        fit = (n0 + n1) <= S
        specs, oks, dsts = [], [], []
        for m in range_constexpr(S):
            if const_expr(second):
                pk = fx.ptr_load(rt["upk"] + (S + fx.Int32(m)))
                ok = fx.Int32(m) < n1
            else:
                in0 = fx.Int32(m) < n0
                pk = in0.select(
                    fx.ptr_load(rt["upk"] + m),
                    fx.ptr_load(rt["upk"] + (S + fx.max(fx.Int32(m) - n0, 0))),
                )
                ok = in0 | (fit & (fx.Int32(m) < n0 + n1))
            pk = ok.select(pk, fx.Int32(0))
            for qq in range_constexpr(INTER // 4 // THREADS):
                sidx = tid + THREADS * qq
                specs.append(
                    (scratch + fx.Int64(lay["a"][0]), pk * (INTER // 2) + 2 * sidx, 2)
                )
                oks.append(ok)
                dsts.append(buf + (m * AROW + 4 * sidx) // 2)
        # S = 16: two poll batches of 8 rows; the real rows fill from row 0, so
        # the second batch is skipped when it holds none (its LDS rows only
        # feed output columns that are never stored).
        if const_expr(S == 16):
            nreal = n1 if second else fit.select(n0 + n1, n0)
            half = len(specs) // 2
            got = mb_poll(
                tag, health, specs[:half], REGION_IDS["a"], batch=16, oks=oks[:half]
            )
            for n in range_constexpr(half):
                fx.ptr_store(
                    fx.Vector.from_elements([got[n][0], got[n][1]], fx.Int32), dsts[n]
                )
            if nreal > S // 2:
                got2 = mb_poll(
                    tag, health, specs[half:], REGION_IDS["a"], batch=16, oks=oks[half:]
                )
                for n in range_constexpr(half):
                    fx.ptr_store(
                        fx.Vector.from_elements([got2[n][0], got2[n][1]], fx.Int32),
                        dsts[half + n],
                    )
        else:
            got = mb_poll(tag, health, specs, REGION_IDS["a"], batch=16, oks=oks)
            for n in range_constexpr(len(specs)):
                fx.ptr_store(
                    fx.Vector.from_elements([got[n][0], got[n][1]], fx.Int32), dsts[n]
                )

    @traced
    def dn_switch(scratch, tag, health, rt, task, u0, u1, buf, tid):
        """Overflow (u0's + u1's picks > S rows): reload u1's rows at its first task."""
        n0 = uniform(fx.ptr_load(rt["upn"] + 0))
        n1 = uniform(fx.ptr_load(rt["upn"] + 1))
        if (u1 != u0) & ((n0 + n1) > S):
            gpu.barrier()
            load_ac(scratch, tag, health, rt, True, buf, tid)
            gpu.barrier()

    @traced
    def dn_compute_c(
        ops,
        task,
        it,
        pf,
        ubase,
        scratch,
        tag,
        rt,
        tid,
        lane,
        wave,
        al,
        red,
        span,
        step=None,
    ):
        """Compact-A down task: B column n = pick n of the task's expert. span =
        (tsplit, t0, t1, bid[, ptab, zst]): this CTA's task range [t0, t1), the first
        task of its second expert, its block id (and, in-stream, the LDS peer table and
        z staging). pf (in-stream): issues the next task's loads; returned."""
        u = task >> 8
        j = task & 255
        h = (u - ubase) & 1
        n0 = uniform(fx.ptr_load(rt["upn"] + 0))
        n1 = uniform(fx.ptr_load(rt["upn"] + 1))
        fit = (n0 + n1) <= S
        rowb = (h == 0).select(fx.Int32(0), fit.select(n0, fx.Int32(0)))
        nv = (h == 0).select(n0, n1)
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        if const_expr(WBF):
            wpw = ops[DSTEPS - 1][8]
            (acc,), nxt = bf_steps(step, ops, task, 2 * wave, al, AROW, lane, rowb, 1)
        else:
            wpw = ops[6]
            for i in range_constexpr(2):
                acc = fp4_mma(
                    ops, 3 * i, al, AROW, lane, acc, 2 * wave + i, task & 1, S, rowb
                )
        par = (it & 1) * (WAVES * 64 * 4)
        fx.ptr_store(acc, red + (par + (wave * 64 + lane) * 4))
        if const_expr(not WBF):
            nxt = pf() if pf is not None else None
        gpu.barrier()
        if const_expr(INSTREAM):
            _tsp, ta_, tb_, _bid, ptab, zst = span
            pdw = wave_peer(ptab, wave)
            # waves 1..7: the previous task's staged z pairs to peer (rank + wave) % W
            push_staged(
                tag, rt, task, it, ubase, n0, n1, ta_, tb_, pdw, zst, lane, wave
            )
        if tid < 8 * S:
            rp = tid % 8
            n = tid // 8
            pk = fx.ptr_load(rt["upk"] + (h * S + fx.min(n, S - 1)))
            tt = pk >> 3
            k = pk & 7
            zv = []
            for h2 in range_constexpr(2):
                rr = 2 * rp + h2
                ys = fx.Float32(0.0)
                for w in range_constexpr(WAVES):
                    ys = ys + fx.ptr_load(
                        red + (par + (w * 64 + 16 * (rr // 4) + n) * 4 + rr % 4)
                    )
                wp = bf_lo(wpw) if h2 == 0 else bf_hi(wpw)
                zv.append(bf16_round(wp * bf16_round(ys)))
            ss = zv[0] * zv[0] + zv[1] * zv[1]
            ss = butterfly(ss, (1, 2, 4))
            if const_expr(INSTREAM):
                zw = bf16_pair(zv[0], zv[1])
                fx.ptr_store(zw, zst + ((it & 1) * (S * 8) + n * 8 + rp))
                pk_ = tt * TOPK + k
                # this rank's own copy (table entry 0; waves 0 and 1 run this epilogue)
                mb_put_if(
                    n < nv,
                    tag,
                    wave_peer(ptab, 0) + fx.Int64(play["zx"][0]),
                    (tag_par(tag) * P + pk_) * (DM // 2) + j * 8 + rp,
                    zw,
                    CM_SYS,
                )
                if (n < nv) & (rp == 0):
                    sa_ = rt["ssacc"] + (h * S + tt)
                    fx.ptr_store(fx.ptr_load(sa_) + ss, sa_)
            else:
                if n < nv:
                    pick = tt * TOPK + k
                    mb_put(
                        tag,
                        scratch + fx.Int64(lay["z"][0]),
                        pick * (DM // 2) + j * 8 + rp,
                        bf16_pair(zv[0], zv[1]),
                    )
                    if rp == 0:
                        sa_ = rt["ssacc"] + (h * S + tt)
                        ssn = fx.ptr_load(sa_) + ss
                        fx.ptr_store(ssn, sa_)
                        # the pick's partial goes out at the expert's last task in this
                        # CTA, not after the CTA's other expert
                        tsp, ta, tb, bid_ = span
                        if (task + 1 == tsp) | (task + 1 == tb):
                            cf = (u * 256) // (tb - ta)
                            mb_put(
                                tag,
                                scratch + fx.Int64(lay["ss2"][0]),
                                pick * 256 + (bid_ - cf),
                                ssn,
                            )

        return nxt

    def wave_peer(ptab, wave):
        """This wave's peer base (rank + wave) % W from the LDS table, as two
        readfirstlane halves."""
        return (fx.Int64(uniform(fx.ptr_load(ptab + (2 * wave + 1)))) << 32) | (
            fx.Int64(uniform(fx.ptr_load(ptab + 2 * wave))) & fx.Int64(0xFFFFFFFF)
        )

    @traced
    def push_staged(tag, rt, task, it, ubase, n0, n1, ta, tb, pdw, zst, lane, wave):
        """Waves 1..7: task - 1's staged z pairs (parity of it - 1) to this wave's
        peer; nothing for the CTA's first task. Every store issues (out of range when
        not taken), so the waitcnt pass counts each one on every path."""
        tp = task - 1
        hp = ((tp >> 8) - ubase) & 1
        nvp = (hp == 0).select(n0, n1)
        pv = (wave >= 1) & (task > ta) & (tp < tb)
        for nh in range_constexpr(S // 8):
            np_ = lane // 8 + 8 * nh
            rpp = lane % 8
            pkp = fx.ptr_load(rt["upk"] + (hp * S + np_))
            pickp = (pkp >> 3) * TOPK + (pkp & 7)
            zw = fx.ptr_load(zst + ((1 - (it & 1)) * (S * 8) + np_ * 8 + rpp))
            mb_put_if(
                pv & (np_ < nvp),
                tag,
                pdw + fx.Int64(play["zx"][0]),
                (tag_par(tag) * P + pickp) * (DM // 2) + (tp & 255) * 8 + rpp,
                zw,
                CM_SYS,
            )

    @traced
    def push_ss(tag, rt, h, u, t0, t1, bid, pdw, lane):
        """Every wave: the CTA's ss partial of each pick of expert slot u (upk half h)
        to its peer's ssx, slot bid - cf (the CTAs cf .. of u's 256 tasks)."""
        nv = fx.ptr_load(rt["upn"] + h)
        cf = (u * 256) // fx.max(t1 - t0, 1)
        pk = fx.ptr_load(rt["upk"] + (h * S + fx.min(lane, S - 1)))
        ssn = fx.ptr_load(rt["ssacc"] + (h * S + (pk >> 3)))
        mb_put_if(
            (lane < nv) & (t1 > t0),
            tag,
            pdw + fx.Int64(play["ssx"][0]),
            (tag_par(tag) * P + pk) * 256 + (bid - cf),
            ssn,
            CM_SYS,
        )

    FPARTS = BLOCKS // S  # in-stream fin: column parts a token (one CTA each)
    FCOLS = DM // FPARTS
    FPP = FCOLS // 2 // 64  # z pairs a lane
    # one peer a wave (ptab), wave = pick slot, whole lane pairs, the sums fit StageE.z
    assert WAVES == W and TOPK == WAVES, (WAVES, W, TOPK)
    assert FCOLS // 2 % 64 == 0 and TOPK * FCOLS <= P * 16, (FCOLS, P)

    @traced
    def stage_fin(own_peer, part_out, tag, health, rt, tid, bid, lane, wave, fl):
        """In-stream combine. CTA b = (token t, column part); wave k = pick slot k of
        t: the pick's z pairs and ss partials (local peer buffer, pushed by the down
        loops of the rank that ran its expert), rstd, bf16(z rstd) rw into LDS; the
        token sum over the 8 slots in order (fp32, one bf16 rounding) -> part_out (the
        full row) and the local mrr (tagged), which stage F polls."""
        par = tag_par(tag)
        t = bid // FPARTS
        prt = bid % FPARTS
        pick = t * TOPK + wave
        nc = fx.ptr_load(rt["enc"] + fx.ptr_load(rt["rid"] + pick))
        rwk = fx.ptr_load(rt["rw"] + pick)
        c0 = prt * (FCOLS // 2) + lane * FPP
        zb = own_peer + fx.Int64(play["zx"][0])
        sb = own_peer + fx.Int64(play["ssx"][0])
        specs = [(zb, (par * P + pick) * (DM // 2) + c0, FPP)]
        oks = [fx.Boolean(True)]
        for i in range_constexpr(4):  # up to 256 partials: a lane's q = lane + 64 i
            q = lane + 64 * i
            specs.append((sb, (par * P + pick) * 256 + q, 1))
            oks.append(q < nc)
        got = mb_poll(
            tag, health, specs, REGION_IDS["zx"], oks=oks, cm=CM_SYS, expect=True
        )
        s_ = fx.Float32(0.0)
        for i in range_constexpr(4):
            s_ = s_ + got[1 + i][0].bitcast(fx.Float32)
        s_ = butterfly(s_, (1, 2, 4, 8, 16, 32))
        rs = hw_rsq(s_ * fx.Float32(1.0 / DM) + fx.Float32(POST_EPS))
        for q in range_constexpr(FPP):
            zw = got[0][q]
            cc = 2 * (lane * FPP + q)
            fx.ptr_store(bf16_round(bf_lo(zw) * rs) * rwk, fl + (wave * FCOLS + cc))
            fx.ptr_store(bf16_round(bf_hi(zw) * rs) * rwk, fl + (wave * FCOLS + cc + 1))
        gpu.barrier()
        if tid < FCOLS // 2:
            lo = fx.ptr_load(fl + 2 * tid)
            hi = fx.ptr_load(fl + (2 * tid + 1))
            for k in range_constexpr(1, TOPK):
                lo = lo + fx.ptr_load(fl + (k * FCOLS + 2 * tid))
                hi = hi + fx.ptr_load(fl + (k * FCOLS + 2 * tid + 1))
            w = bf16_pair(lo, hi)
            col = prt * FCOLS + 2 * tid
            bo.buffer_store(w, rsrc(part_out), (t * DM + col) // 2)
            mb_put_sys(
                tag,
                own_peer + fx.Int64(play["mrr"][0]),
                (par * S + t) * (DM // 2) + col // 2,
                w,
            )
        gpu.barrier()

    @traced
    def stage_final(scratch, out, tag, health, rt, tid, bid, lane, zl):
        npk = uniform(fx.ptr_load(rt["np_"] + 0))
        part = tid % 8
        for hh in range_constexpr((P * 8 + THREADS - 1) // THREADS):
            pi = tid // 8 + (THREADS // 8) * hh
            if pi < npk:
                final_pick(scratch, tag, health, rt, pi, part, bid, zl)

    @traced
    def final_pick(scratch, tag, health, rt, pi, part, bid, zl):
        pick = fx.ptr_load(rt["plist"] + pi)
        zspec = (scratch + fx.Int64(lay["z"][0]), pick * (DM // 2) + bid * 8 + part, 1)
        # the CTA-aggregated partials of the pick's expert: CTAs cf .. cl
        nu_ = uniform(fx.ptr_load(rt["nu"] + 0))
        el_ = xslot(rt, fx.ptr_load(rt["rid"] + pick), rt["rank"] * EL)
        u = fx.ptr_load(rt["uslot"] + fx.min(fx.max(el_, 0), XEL - 1))
        cf = (u * 256) // nu_
        nc = (u * 256 + 255) // nu_ - cf + 1
        specs = [
            (
                scratch + fx.Int64(lay["ss2"][0]),
                pick * 256 + fx.min(part + 8 * q, 255),
                1,
            )
            for q in range(32)
        ]
        oks = [(part + 8 * q) < nc for q in range(32)]
        got = mb_poll(
            tag,
            health,
            specs + [zspec],
            REGION_IDS["ss"],
            batch=33,
            oks=oks + [fx.Boolean(True)],
            expect=True,
        )
        s_ = fx.Float32(0.0)
        for q in range_constexpr(32):
            s_ = s_ + got[q][0].bitcast(fx.Float32)
        zw = got[32][0]
        s_ = butterfly(s_, (1, 2, 4))
        fx.ptr_store(bf_lo(zw), zl + (pi * 16 + 2 * part))
        fx.ptr_store(bf_hi(zw), zl + (pi * 16 + 2 * part + 1))
        if part == 0:
            fx.ptr_store(
                hw_rsq(s_ * fx.Float32(1.0 / DM) + fx.Float32(POST_EPS)),
                rt["rstd"] + pi,
            )

    # ------------------------------------------------------------ stage E': partial push + EP all-reduce
    @traced
    def final_push(scratch, part_out, pl, tag, rt, tid, bid, lane, zl, rank):
        """CTA b's [S x 16] EP partial (slot order, the reference rounding) -> part_out
        (local) and slot [parity][rank] of the block owner's MOEP."""
        gpu.barrier()
        par = tag_par(tag)
        if tid < 8 * S:
            rp = tid % 8
            tt = tid // 8
            ov = []
            for h2 in range_constexpr(2):
                rr = 2 * rp + h2
                acc = fx.Float32(0.0)
                for k in range_constexpr(TOPK):
                    p = tt * TOPK + k
                    ix = fx.ptr_load(rt["pidx"] + p)
                    eid = fx.ptr_load(rt["rid"] + p)
                    isl = xslot(rt, eid, rank * EL) >= 0
                    ixc = fx.min(fx.max(ix, 0), P - 1)
                    zz = fx.ptr_load(zl + (ixc * 16 + rr))
                    rs = fx.ptr_load(rt["rstd"] + ixc)
                    yn = bf16_round(zz * rs)
                    acc = acc + isl.select(
                        yn * fx.ptr_load(rt["rw"] + p), fx.Float32(0.0)
                    )
                ov.append(acc)
            w = bf16_pair(ov[0], ov[1])
            bo.buffer_store(w, rsrc(part_out), (tt * DM + bid * 16 + 2 * rp) // 2)
            pd = sel_peer(pl, bid // CPRX)
            mb_put_sys(
                tag,
                pd + fx.Int64(play["moep"][0]),
                ((par * W + rank) * S + tt) * (DM // 2) + bid * 8 + rp,
                w,
            )

    @traced
    def ar_reduce(scratch, own_peer, tag, health, tid, bid, pl=None, rank=None):
        """The W ranks' slots of this CTA's columns, summed in rank order (fp32) ->
        bf16 -> every rank's mrr (tagged); stage F polls its K slice there."""
        par = tag_par(tag)
        # the block owner: W slots in rank order -> every rank
        if (tid < 8 * S) & ((bid // CPRX) == rank):
            rp = tid % 8
            tt = tid // 8
            specs = [
                (
                    own_peer + fx.Int64(play["moep"][0]),
                    ((par * W + src) * S + tt) * (DM // 2) + bid * 8 + rp,
                    1,
                )
                for src in range(W)
            ]
            got = mb_poll(tag, health, specs, REGION_IDS["moep"], cm=CM_SYS)
            lo = bf_lo(got[0][0])
            hi = bf_hi(got[0][0])
            for src in range_constexpr(1, W):
                lo = lo + bf_lo(got[src][0])
                hi = hi + bf_hi(got[src][0])
            wr = bf16_pair(lo, hi)
            for pb in pl:
                mb_put_sys(
                    tag,
                    pb + fx.Int64(play["mrr"][0]),
                    (par * S + tt) * (DM // 2) + bid * 8 + rp,
                    wr,
                )
        gpu.barrier()

    # ------------------------------------------------------------ stage F: post_expert_proj
    def pp_tile(bid, i):
        return bid // KSP

    def pp_loads(w_pp, bid, lane, wave):
        k0 = (bid % KSP) * KR
        ops = []
        for i in range_constexpr(TPC):
            for ci in range_constexpr(CPW):
                c = wave + WAVES * ci
                ops.append(
                    wtile(w_pp, "pp", pp_tile(bid, i) * 16, DM, k0 + c * KCH, lane)
                )
        return ops

    def py_slot(part, tile, tt, rr):
        """K part `part`'s partial of (tile, row rr, token tt) in the py region
        (token-major)."""
        return (part * NTL + tile) * 16 * S + tt * 16 + rr

    @traced
    def post_proj(
        w_pp_ops, scratch, peer, pl, tag, health, tid, bid, lane, wave, rank, ml, red
    ):
        # lane math through an opaque move: with MROW == XQROW LLVM otherwise reuses stage A's
        # LDS addresses here, holding them across the whole kernel (spills)
        lane = fresh(lane)
        par = tag_par(tag)
        g = lane // 16
        kh = bid % KSP
        k0 = kh * KR
        # this CTA's K slice of the all-reduced MoE output, polled from the tagged mrr
        # pairs in this rank's peer buffer straight into LDS
        nm = S * KR // 8
        assert nm % THREADS == 0, nm
        mspecs, dsts = [], []
        for i in range_constexpr(nm // THREADS):
            e = tid + THREADS * i
            t = e // (KR // 8)
            kk = (e % (KR // 8)) * 8
            pb_ = (par * S + t) * (DM // 2) + (k0 + kk) // 2
            mspecs += [
                (peer + fx.Int64(play["mrr"][0]), pb_, 2),
                (peer + fx.Int64(play["mrr"][0]), pb_ + 2, 2),
            ]
            dsts.append(ml + (t * MROW + kk) // 2)
        gmr = mb_poll(tag, health, mspecs, REGION_IDS["mrr"], cm=CM_SYS)
        for i in range_constexpr(nm // THREADS):
            fx.ptr_store(
                fx.Vector.from_elements(
                    [
                        gmr[2 * i][0],
                        gmr[2 * i][1],
                        gmr[2 * i + 1][0],
                        gmr[2 * i + 1][1],
                    ],
                    fx.Int32,
                ),
                dsts[i],
            )
        gpu.barrier()
        t = fx.min(lane % 16, S - 1)
        accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(TPC)]
        for i in range_constexpr(TPC):
            for ci in range_constexpr(CPW):
                c = wave + WAVES * ci
                for qq in range_constexpr(4):
                    if const_expr(F8):
                        kk = c * KCH + kofs(g, qq)
                    else:
                        kk = c * KCH + 8 * g + 32 * qq
                    b = fx.Vector(
                        fx.ptr_load(
                            ml + (t * MROW + kk) // 2,
                            result_type=fx.Vector.make_type(4, fx.Int32),
                        )
                    ).bitcast(fx.BFloat16)
                    accs[i] = mfma_bf16(
                        wop(w_pp_ops[i * CPW + ci], qq, lane).bitcast(fx.BFloat16),
                        b,
                        accs[i],
                    )
        for i in range_constexpr(TPC):
            acc = row_scale(accs[i], w_pp_ops[i * CPW], F8)
            fx.ptr_store(acc, red + ((wave * TPC + i) * 64 + lane) * 4)
        gpu.barrier()
        if tid < TPC * 8 * S:
            i = tid // (8 * S)
            # 8 lanes = one token's 64 contiguous y bytes: the push to every rank coalesces
            rp = tid % 8
            tt = (tid // 8) % S
            v = []
            for h2 in range_constexpr(2):
                rr = 2 * rp + h2
                s_ = fx.Float32(0.0)
                for w in range_constexpr(WAVES):
                    s_ = s_ + fx.ptr_load(
                        red + (((w * TPC + i) * 64 + 16 * (rr // 4) + tt) * 4 + rr % 4)
                    )
                v.append(s_)
            tile = bid // KSP
            # K parts 1 .. KSP-1 put their partial (slot kh - 1); part 0 sums all parts in order
            if kh != 0:
                for h2 in range_constexpr(2):
                    mb_put(
                        tag,
                        scratch + fx.Int64(lay["py"][0]),
                        py_slot(kh - 1, tile, tt, 2 * rp + h2),
                        v[h2],
                    )
            else:
                got = mb_poll(
                    tag,
                    health,
                    [
                        (
                            scratch + fx.Int64(lay["py"][0]),
                            py_slot(q - 1, tile, tt, 2 * rp + h2),
                            1,
                        )
                        for q in range(1, KSP)
                        for h2 in range(2)
                    ],
                    REGION_IDS["py"],
                )
                y0 = v[0]
                y1 = v[1]
                for q in range_constexpr(KSP - 1):
                    y0 = y0 + got[2 * q][0].bitcast(fx.Float32)
                    y1 = y1 + got[2 * q + 1][0].bitcast(fx.Float32)
                col = (rank * RS_POST) + tile * 16 + 2 * rp
                idx = (par * S + tt) * (HID // 2) + col // 2
                for pb in pl:
                    mb_put_sys(tag, pb + fx.Int64(play["y"][0]), idx, bf16_pair(y0, y1))

    # ------------------------------------------------------------ stage G: post-FFN norm, residual, next norm
    @traced
    def tok_rstd2(
        scratch,
        region,
        tag,
        health,
        tid,
        lane,
        rs_out,
        eps1,
        eps2,
        bid,
        red,
        part=0,
    ):
        """One round for two norms of a token. Every CTA put 4 partials of token t at
        ((t * BLOCKS + CTA) * 4 + j): P1 = sum o^2, P2 = sum (a s)^2, P3 = sum (a s)(b o),
        P4 = sum (b o)^2 for s' = a s + b (o r1). Reducer CTA 255 - t sums the 256 CTAs in a
        fixed order: r1 = rsqrt(P1 / HID + eps1), r2 = rsqrt((P2 + 2 r1 P3 + r1^2 P4) / HID + eps2)
        (r2 from the unrounded o r1). rs_out[t] = r1, rs_out[S + t] = r2 on every CTA.
        part 1 / 2: only the reduction / only the read of (r1, r2) (the G -> QKV fold
        runs QKV's MFMAs in between)."""
        rbase = scratch + fx.Int64(lay[region][0])
        if const_expr(part != 2):  # the reducer CTAs' round
            tred = bid >= BLOCKS - S
            if tred:
                t = BLOCKS - 1 - bid
                va = fx.Float32(0.0)
                vb = fx.Float32(0.0)
                if tid < 2 * BLOCKS:
                    got = mb_poll(
                        tag,
                        health,
                        [(rbase, (t * BLOCKS + tid // 2) * 4 + 2 * (tid % 2), 2)],
                        REGION_IDS[region],
                    )
                    va = got[0][0].bitcast(fx.Float32)
                    vb = got[0][1].bitcast(fx.Float32)
                va = butterfly(va, (32, 16, 8, 4, 2))  # lanes of one parity: 32 CTAs
                vb = butterfly(vb, (32, 16, 8, 4, 2))
                if lane < 2:
                    fx.ptr_store(va, red + (tid // 64) * 4 + 2 * lane)
                    fx.ptr_store(vb, red + (tid // 64) * 4 + 2 * lane + 1)
                gpu.barrier()
                if tid == 0:
                    p = [fx.Float32(0.0) for _ in range(4)]
                    for w in range_constexpr(WAVES):
                        for j in range_constexpr(4):
                            p[j] = p[j] + fx.ptr_load(red + w * 4 + j)
                    # red slot order: lane 0 -> (P1, P2), lane 1 -> (P3, P4)
                    r1 = hw_rsq(p[0] * fx.Float32(1.0 / HID) + fx.Float32(eps1))
                    q = p[1] + fx.Float32(2.0) * r1 * p[2] + r1 * r1 * p[3]
                    r2 = hw_rsq(q * fx.Float32(1.0 / HID) + fx.Float32(eps2))
                    mb_put(tag, rbase, 4 * S * BLOCKS + 2 * t, r1)
                    mb_put(tag, rbase, 4 * S * BLOCKS + 2 * t + 1, r2)
        if const_expr(part != 1):  # every CTA reads (r1, r2)
            if tid < S:
                got2 = mb_poll(
                    tag,
                    health,
                    [(rbase, 4 * S * BLOCKS + 2 * tid, 2)],
                    REGION_IDS[region],
                )
                fx.ptr_store(got2[0][0].bitcast(fx.Float32), rs_out + tid)
                fx.ptr_store(got2[0][1].bitcast(fx.Float32), rs_out + (S + tid))
            gpu.barrier()

    def put4(tag, scratch, region, tt, bid, q1, q2, q3, q4):
        base = scratch + fx.Int64(lay[region][0])
        i0 = (tt * BLOCKS + bid) * 4
        bo.buffer_store(
            fx.Vector.from_elements(
                [q1.bitcast(fx.Int32), tag, q2.bitcast(fx.Int32), tag], fx.Int32
            ),
            rsrc(base),
            i0 * 2,
            cache_modifier=CM_DEV,
        )
        bo.buffer_store(
            fx.Vector.from_elements(
                [q3.bitcast(fx.Int32), tag, q4.bitcast(fx.Int32), tag], fx.Int32
            ),
            rsrc(base),
            (i0 + 2) * 2,
            cache_modifier=CM_DEV,
        )

    # G -> QKV norm fold. xn = bf16(bf16(s r2) w_in) with s = a + b bf16(z r1) is linear in
    # the token scalars r1, r2 (roundings aside), so G publishes P = bf16(w_in a) and
    # Q = bf16(w_in b z) before the norm round, QKV runs its MFMAs on both and combines
    # r2 (accP + r1 accQ) when the round lands. The residual stream and xn_out keep the
    # unfolded arithmetic.
    def pq_unit(k, t):
        """The 16 B unit of P / Q column k, token t: ordered (128-K chunk, MFMA step qq,
        lane group g, token) as stage_qkv8_f1 reads its B operands."""
        if const_expr(F8):  # f8_tile_load's K permutation (kofs)
            qq = 2 * ((k % 128) // 64) + (k % 16) // 8
            g = (k % 64) // 16
        else:
            qq = (k % 128) // 32
            g = (k % 32) // 8
        return (((k // 128) * 4 + qq) * 4 + g) * S + t

    @traced
    def stage_g_f1(
        peer, scratch, w_pff, alpha, beta, w_in, tag, health, tid, bid, lane, nb=None
    ):
        tid = fresh(tid)  # no cross-stage CSE of tid-derived offsets (S=16 spills)
        par = tag_par(tag)
        pp = tid % 16
        tt = fx.min(tid // 16, S - 1)
        live = tid < 16 * S
        c = bid * 32 + 2 * pp
        # data-independent loads first
        if const_expr(NB):  # the mid stream from stage A (LDS)
            mv = fx.Vector(
                fx.ptr_load(
                    nb + (tt * 32 + 2 * pp),
                    result_type=fx.Vector.make_type(2, fx.Float32),
                )
            )
            st = [mv[0].bitcast(fx.Int32), mv[1].bitcast(fx.Int32)]
        else:
            st = ld_vec(scratch + fx.Int64(lay["smid"][0]), tt * HID + c, 2, CM_DEV)
        wpf = ld_i32(w_pff, c // 2)
        al = ld_vec(alpha, c, 2)
        be = ld_vec(beta, c, 2)
        wi = None if LAST else ld_i32(w_in, c // 2)
        z0 = fx.Float32(0.0)
        z1 = fx.Float32(0.0)
        if live:
            got = mb_poll(
                tag,
                health,
                [
                    (
                        peer + fx.Int64(play["y"][0]),
                        (par * S + tt) * (HID // 2) + bid * 16 + pp,
                        1,
                    )
                ],
                REGION_IDS["y"],
                cm=CM_SYS,
            )
            yw = got[0][0]
            z0 = bf16_round(bf_lo(wpf) * bf_lo(yw))
            z1 = bf16_round(bf_hi(wpf) * bf_hi(yw))
        a0 = al[0].bitcast(fx.Float32) * st[0].bitcast(fx.Float32)
        a1 = al[1].bitcast(fx.Float32) * st[1].bitcast(fx.Float32)
        b0 = be[0].bitcast(fx.Float32) * z0
        b1 = be[1].bitcast(fx.Float32) * z1
        q1 = butterfly(z0 * z0 + z1 * z1, (1, 2, 4, 8))
        q2 = butterfly(a0 * a0 + a1 * a1, (1, 2, 4, 8))
        q3 = butterfly(a0 * b0 + a1 * b1, (1, 2, 4, 8))
        q4 = butterfly(b0 * b0 + b1 * b1, (1, 2, 4, 8))
        if live & (pp == 0):
            put4(tag, scratch, "ssg4", tt, bid, q1, q2, q3, q4)
        if const_expr(not LAST):
            if live:
                pw = bf16_pair(a0 * bf_lo(wi), a1 * bf_hi(wi))
                qw = bf16_pair(b0 * bf_lo(wi), b1 * bf_hi(wi))
                # dword (c % 8) / 2 of the 16 B unit (tt, c / 8), in the order stage_qkv8_f1's
                # MFMA B operands read them: one contiguous run a load
                for region, w in (("xn", pw), ("xn2", qw)):
                    bo.buffer_store(
                        w,
                        rsrc(scratch + fx.Int64(lay[region][0])),
                        pq_unit(c, tt) * 4 + (c % 8) // 2,
                        cache_modifier=CM_DEV,
                    )
            rocdl.s_waitcnt(vmcnt=0, expcnt=0, lgkmcnt=0)
            gpu.barrier()
            if tid == 0:
                mb_put(tag, scratch + fx.Int64(lay["xnf"][0]), bid, fx.Int32(1))
        return z0, z1, a0, a1, be, wi

    @traced
    def stage_g_f2(stream_out, xn_out, tid, bid, rsl, z0, z1, a0, a1, be, wi):
        """Stage G after the norm round: the residual stream and, but for the last layer,
        xn_out (no reader in the launch, so it runs after QKV's K-eighth puts)."""
        tid = fresh(tid)
        pp = tid % 16
        tt = fx.min(tid // 16, S - 1)
        live = tid < 16 * S
        c = bid * 32 + 2 * pp
        r1 = fx.ptr_load(rsl + tt)
        m0 = bf16_round(z0 * r1)
        m1 = bf16_round(z1 * r1)
        s0 = a0 + be[0].bitcast(fx.Float32) * m0
        s1 = a1 + be[1].bitcast(fx.Float32) * m1
        if live:
            bo.buffer_store(
                fx.Vector.from_elements(
                    [s0.bitcast(fx.Int32), s1.bitcast(fx.Int32)], fx.Int32
                ),
                rsrc(stream_out),
                tt * HID + c,
            )
        if const_expr(not LAST):
            r2 = fx.ptr_load(rsl + (S + tt))
            if live:
                xw = bf16_pair((s0 * r2) * bf_lo(wi), (s1 * r2) * bf_hi(wi))
                bo.buffer_store(xw, rsrc(xn_out), (tt * HID + c) // 2)

    # ------------------------------------------------------------ stage O: o-norm x gate, o_proj, push
    # with the fused attention, the CTAs that take no part in its split issue their o_proj
    # tiles at the merge's entry (FA.hooks), ahead of the attention output
    FA_HOOKS = {} if FA is None else FA.hooks
    SPLIT_CTAS = BLOCKS if FA is None else FA.split_ctas
    O_EARLY = SPLIT_CTAS < BLOCKS
    # s_sleep between polls of the merged rows. SWA: every CTA polls the lines the merges are
    # storing, and each poll delays those stores.
    AO_SLEEP = 32 if key.attn == "swa" else 1

    def o_loads_if(ok, w_o, bid, lane, wave):
        """o_loads as predicated loads (bf_tile_load_mma addresses and policy; zeros and no
        memory access when not ok)."""
        ops = []
        for i in range_constexpr(2):
            for ci in range_constexpr(CO):
                rowm = bid * 32 + 16 * i + lane % 16
                kk = (wave + WAVES * ci) * KCH + 8 * (lane // 16)
                ops.append(
                    [
                        ld_vec_if(
                            ok,
                            w_o,
                            (rowm * OK_K + kk + 32 * qq) // 2,
                            4,
                            HID * OK_K * 2,
                            CM_NT,
                        )
                        for qq in range(4)
                    ]
                )
        return ops

    def o_loads(w_o, bid, lane, wave):
        """o_proj rows 32b .. 32b+32 (2 tiles) x this wave's CO chunks of K = OK_K (2048 /
        1024). O_EARLY: the non-split CTAs' tiles were issued at the merge, the split CTAs'
        are issued here; each copy is zero on the other class."""
        if O_EARLY:
            early = FA_HOOKS.pop("early")
            late = o_loads_if(bid < SPLIT_CTAS, w_o, bid, lane, wave)
            return [
                [
                    fx.Vector.from_elements([e[k] + l_[k] for k in range(4)], fx.Int32)
                    for e, l_ in zip(ev, lv)
                ]
                for ev, lv in zip(early, late)
            ]
        return o_loads_stock(w_o, bid, lane, wave)

    def o_loads_stock(w_o, bid, lane, wave):
        ops = []
        for i in range_constexpr(2):
            for ci in range_constexpr(CO):
                c = wave + WAVES * ci
                ops.append(
                    bf_tile_load_mma(w_o, bid * 32 + 16 * i, OK_K, c * KCH, lane)
                )
        return ops

    @traced
    def stage_o(
        o_ops,
        attn_o,
        attn_g,
        g_stride,
        pl,
        tag,
        tid,
        bid,
        lane,
        wave,
        rank,
        yl,
        red,
        ao=None,
    ):
        """Y = bf16(o rms(o) sigmoid(g)) per 64-wide head (the gated o-norm: fp32,
        one rounding) into LDS for every CTA (fused attention: the merge publishes
        the gated rows and stage O stores them), then o_proj rows 32b.. (this rank's
        K slice), the bf16 partial pushed into slot [par][rank] of the block owner's
        OP."""
        tid = fresh(tid)  # no cross-stage CSE of tid-derived offsets (S=16 spills)
        lane = fresh(lane)
        par = tag_par(tag)
        g = lane // 16
        npc = S * OK_K // 8
        for i in range_constexpr((npc + THREADS - 1) // THREADS):
            e = tid + THREADS * i
            t = fx.min(e // (OK_K // 8), S - 1)
            kk = (e % (OK_K // 8)) * 8
            if const_expr(ao is None):
                xv = ld_vec(attn_o, (t * OK_K + kk) // 2, 4)
                gv = ld_vec(attn_g, (t * g_stride + kk) // 2, 4)
                ow = o_gate(xv, gv)
            else:  # the fused attention: the gated merged rows as tagged pairs
                got = mb_poll(
                    tag,
                    ao[1],
                    [
                        (ao[0], (t * OK_K + kk) // 2, 2),
                        (ao[0], (t * OK_K + kk) // 2 + 2, 2),
                    ],
                    43,
                    sleep=AO_SLEEP,
                )
                ow = got[0] + got[1]
            if e < npc:
                fx.ptr_store(
                    fx.Vector.from_elements(ow, fx.Int32), yl + (t * YROW + kk) // 2
                )
        gpu.barrier()
        t = fx.min(lane % 16, S - 1)
        accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
        for i in range_constexpr(2):
            for ci in range_constexpr(CO):
                c = wave + WAVES * ci
                for qq in range_constexpr(4):
                    kk = c * KCH + 8 * g + 32 * qq
                    b = fx.Vector(
                        fx.ptr_load(
                            yl + (t * YROW + kk) // 2,
                            result_type=fx.Vector.make_type(4, fx.Int32),
                        )
                    ).bitcast(fx.BFloat16)
                    aop = o_ops[i * CO + ci][qq]
                    accs[i] = mfma_bf16(aop.bitcast(fx.BFloat16), b, accs[i])
        for i in range_constexpr(2):
            fx.ptr_store(accs[i], red + ((wave * 2 + i) * 64 + lane) * 4)
        gpu.barrier()
        if tid < 16 * S:
            pp = tid % 16  # row pair of the CTA's 32 rows
            tt = tid // 16
            v = []
            for h2 in range_constexpr(2):
                rr = 2 * pp + h2
                s_ = fx.Float32(0.0)
                for w in range_constexpr(WAVES):
                    s_ = s_ + fx.ptr_load(
                        red
                        + (
                            ((w * 2 + rr // 16) * 64 + 16 * ((rr % 16) // 4) + tt) * 4
                            + rr % 4
                        )
                    )
                v.append(s_)
            w2 = bf16_pair(v[0], v[1])
            pd = sel_peer(pl, bid // CPRX)
            mb_put_sys(
                tag,
                pd + fx.Int64(play["op"][0]),
                ((par * W + rank) * S + tt) * (HID // 2) + bid * 16 + pp,
                w2,
            )

    # ------------------------------------------------------------ stage AB: attention boundary
    # Stage AB's norms with 64 partial-sum producers a token and no reducer CTA: CTA b
    # holds column block gcb = 8 (b / 32) + b % 8 (128 columns) of the S / 4 tokens of
    # group gg = (b % 32) / 8 (thread pp = tid % 64, token row tid / 64), so a token's 4
    # partial sums come from 64 CTAs and every consumer computes (r1, r2) itself. The same
    # CTA sets cover a rank's columns as before (owners and xf unchanged).
    NTG = S // 4  # tokens a group
    NBLK = HID // 128  # producers a token

    def nmap(bid, tid):
        gcb = 8 * (bid // 32) + bid % 8
        gg = (bid % 32) // 8
        pp = tid % 64
        tt = fx.min(NTG * gg + tid // 64, S - 1)
        return gcb, pp, tt, tid < 64 * NTG, gcb * 128 + 2 * pp

    def nsums(q):
        """Lane sums of the 4 partials (one producer a lane) -> (r1, r2), identical on
        every CTA."""
        t = [readlane(butterfly(v, (32, 16, 8, 4, 2, 1)), 0) for v in q]
        r1 = hw_rsq(t[0] * fx.Float32(1.0 / HID) + fx.Float32(POST_EPS))
        qq = t[1] + fx.Float32(2.0) * r1 * t[2] + r1 * r1 * t[3]
        return r1, hw_rsq(qq * fx.Float32(1.0 / HID) + fx.Float32(PRE_EPS))

    @traced
    def stage_ab(
        peer,
        scratch,
        stream_pre,
        alpha_a,
        beta_a,
        w_pffn,
        tag,
        health,
        tid,
        bid,
        lane,
        pl=None,
        rank=None,
    ):
        """CTA b's cells (nmap): the W o_proj partials in rank order (fp32 -> bf16, the
        all-reduce output), post_attn_norm (weightless, 1e-8), gated residual on the fp32
        stream, pre_feedforward_layernorm -> ffn_in (local, + flag) and the mid stream.
        The block owner pushes orr and the cell's 4 norm partial sums to every rank; every
        CTA polls its token's orr pair and the token's 64 producers' sums in one poll.
        At 8 rows only the owner part runs (stage A builds x and the mid stream)."""
        tid = fresh(tid)  # no cross-stage CSE of tid-derived offsets (S=16 spills)
        par = tag_par(tag)
        gcb, pp, tt, live, c = nmap(bid, tid)
        st = ld_vec(stream_pre, tt * HID + c, 2)
        al = ld_vec(alpha_a, c, 2)
        be = ld_vec(beta_a, c, 2)
        wf = ld_i32(w_pffn, c // 2)
        pbase = fx.Int64(play["ssa4p"][0])
        # the block owner: W partials in rank order -> bf16 -> every rank
        if live & ((bid // CPRX) == rank):
            specs = [
                (
                    peer + fx.Int64(play["op"][0]),
                    ((par * W + src) * S + tt) * (HID // 2) + c // 2,
                    1,
                )
                for src in range(W)
            ]
            got = mb_poll(tag, health, specs, REGION_IDS["op"], cm=CM_SYS)
            a0 = bf_lo(got[0][0])
            a1 = bf_hi(got[0][0])
            for src in range_constexpr(1, W):
                a0 = a0 + bf_lo(got[src][0])
                a1 = a1 + bf_hi(got[src][0])
            wr = bf16_pair(a0, a1)
            oo0 = bf_lo(wr)
            oo1 = bf_hi(wr)
            pa0 = al[0].bitcast(fx.Float32) * st[0].bitcast(fx.Float32)
            pa1 = al[1].bitcast(fx.Float32) * st[1].bitcast(fx.Float32)
            pb0 = be[0].bitcast(fx.Float32) * oo0
            pb1 = be[1].bitcast(fx.Float32) * oo1
            BF6 = (1, 2, 4, 8, 16, 32)
            p1 = butterfly(oo0 * oo0 + oo1 * oo1, BF6)
            p2 = butterfly(pa0 * pa0 + pa1 * pa1, BF6)
            p3 = butterfly(pa0 * pb0 + pa1 * pb1, BF6)
            p4 = butterfly(pb0 * pb0 + pb1 * pb1, BF6)
            if pp == 0:
                i0 = ((par * S + tt) * NBLK + gcb) * 4
                for pb in pl:
                    for h_, (u, v) in enumerate(((p1, p2), (p3, p4))):
                        bo.buffer_store(
                            fx.Vector.from_elements(
                                [u.bitcast(fx.Int32), tag, v.bitcast(fx.Int32), tag],
                                fx.Int32,
                            ),
                            rsrc(pb + pbase),
                            (i0 + 2 * h_) * 2,
                            cache_modifier=CM_SYS,
                        )
            for pb in pl:
                mb_put_sys(
                    tag,
                    pb + fx.Int64(play["orr"][0]),
                    (par * S + tt) * (HID // 2) + c // 2,
                    wr,
                )
        if const_expr(NB):  # stage A builds x and the mid stream
            return
        o0 = fx.Float32(0.0)
        o1 = fx.Float32(0.0)
        qv = [fx.Float32(0.0) for _ in range(4)]
        if live:
            i0 = ((par * S + tt) * NBLK + lane) * 4
            got = mb_poll(
                tag,
                health,
                [
                    (
                        peer + fx.Int64(play["orr"][0]),
                        (par * S + tt) * (HID // 2) + c // 2,
                        1,
                    ),
                    (peer + pbase, i0, 2),
                    (peer + pbase, i0 + 2, 2),
                ],
                REGION_IDS["ssa4p"],
                cm=CM_SYS,
            )
            o0 = bf_lo(got[0][0])
            o1 = bf_hi(got[0][0])
            qv = [
                got[1][0].bitcast(fx.Float32),
                got[1][1].bitcast(fx.Float32),
                got[2][0].bitcast(fx.Float32),
                got[2][1].bitcast(fx.Float32),
            ]
        r1, r2 = nsums(qv)
        a0 = al[0].bitcast(fx.Float32) * st[0].bitcast(fx.Float32)
        a1 = al[1].bitcast(fx.Float32) * st[1].bitcast(fx.Float32)
        n0 = bf16_round(o0 * r1)
        n1 = bf16_round(o1 * r1)
        s0 = a0 + be[0].bitcast(fx.Float32) * n0
        s1 = a1 + be[1].bitcast(fx.Float32) * n1
        if live:
            bo.buffer_store(
                fx.Vector.from_elements(
                    [s0.bitcast(fx.Int32), s1.bitcast(fx.Int32)], fx.Int32
                ),
                rsrc(scratch + fx.Int64(lay["smid"][0])),
                tt * HID + c,
                cache_modifier=CM_DEV,
            )
            bo.buffer_store(
                bf16_pair((s0 * r2) * bf_lo(wf), (s1 * r2) * bf_hi(wf)),
                rsrc(scratch + fx.Int64(lay["xin"][0])),
                (tt * HID + c) // 2,
                cache_modifier=CM_DEV,
            )
        rocdl.s_waitcnt(vmcnt=0, expcnt=0, lgkmcnt=0)
        gpu.barrier()
        if tid == 0:
            mb_put(tag, scratch + fx.Int64(lay["xf"][0]), bid, fx.Int32(1))

    # ------------------------------------------------------------ stage QKV: next layer's qkv+gate
    # Head-aligned tile map: group gq < NH = HQ + 2 HKV holds the 4 tiles of head gq (q heads, then k,
    # then v) + gate tile NQKVT + gq; groups NH .. hold the other gate tiles (5 a group, the tail padded).
    # After the K-split partial sums, CTA k8 of the group owns the tokens t = k8 (mod 8) for all its rows,
    # so it holds whole heads and finishes them (qk-norm, RoPE, q / KV stores). The qkv rows also go to
    # the scratch region. The x eighth is the MFMA B operand straight from registers; the weights load in
    # the MFMA A-operand layout (bf_tile_load_mma).
    NH = HQ + 2 * HKV
    NQKVT = QKV_ROWS // 16
    assert NQT == 5 and NH <= 32 and S % 8 == 0, (NQT, NH, S)

    def q8_tile(gq, n):
        """Tile index (traced) of chunk-tile n of group gq (the head-aligned map)."""
        head = gq < NH
        if const_expr(n < 4):
            return head.select(4 * gq + n, NQKVT + NH + NQT * (gq - NH) + n)
        return head.select(NQKVT + gq, NQKVT + NH + NQT * (gq - NH) + n)

    def q8_loads(w_qkvg, bid, lane, wave, n0, n1):
        k8 = bid % 8
        gq = bid // 8
        out = []
        for n in range_constexpr(n0, n1):
            tl = q8_tile(gq, n)
            row16 = fx.min(tl, NQTILES - 1) * 16
            k = k8 * XQ8 + wave * KCH
            if const_expr(F8):
                out.append(f8_tile_load(w_qkvg, row16, HID, k, lane, WS["qkvg"]))
            else:
                out.append(bf_tile_load_mma(w_qkvg, row16, HID, k, lane))
        return out

    def fin_pre_s(slots, pos, k_scale, v_scale, bid, wave):
        """The owner wave's token (wave j < S / 8 owns t = k8 + 8 j; other waves clamped):
        its position and slot (int64 low words) and its head kind's kv_fp8 scale word, as
        scalar loads ahead of the qx poll."""
        tt = bid % 8 + 8 * fx.min(uniform(wave), S // 8 - 1)

        def ld_s(ptr, i):
            return fx.Int32(
                bo.buffer_load(
                    rsrc(ptr), i, vec_width=1, cache_modifier=0, is_scalar=True
                )
            )

        pre = {"slot": ld_s(slots, tt * 2)}
        if const_expr(key.next_rope):
            pre["ps"] = ld_s(pos, tt * 2)
        if const_expr(key.kv_fp8):
            pre["sc"] = ld_s(((bid // 8) >= HQ + HKV).select(v_scale, k_scale), 0)
        return pre

    def fin_pre_v(pre, cos_sin, bid, tid, lane):
        """The cos / sin of the owner lane's pair (head-group owner lanes; zeros elsewhere)."""
        if const_expr(key.next_rope):
            ok = ((bid // 8) < NH) & (tid < 64 * (S // 8)) & (lane < 32)
            cb = pre["ps"] * HD + lane
            pre["c"] = ld_i32_if(ok, cos_sin, cb, OOB_BOUND).bitcast(fx.Float32)
            pre["sn"] = ld_i32_if(ok, cos_sin, cb + HD // 2, OOB_BOUND).bitcast(
                fx.Float32
            )
        return pre

    @traced
    def vllm_finish(w2, hh, tt, p, q_out, k_cache, v_cache, pre):
        """The owner's head finish: head hh (uniform), token tt (uniform in the wave), lane p = pair
        (2p, 2p + 1) of the head; w2 = the bf16 pair of the qkv GEMV.
        q / k as vLLM's fused_muse_spark_qknorm_rope_kv_insert: weightless qk-norm, then GPT-J RoPE in
        fp32 with the fp32 cos / sin, one RNE bf16 rounding (bf16_pair); q without qk_scale. V passes
        through (the bf16 GEMV). K / V pairs go as one bf16 dword into the LBHNC cache, element
        ((slot >> 4) * bstride + (kv * 16 + (slot & 15)) * 128 + 64 isv + 2p), bstride = v_cache (the
        block stride in elements, a value, not a pointer); slot < 0 (padded rows) skipped. The block
        base is 64-bit and wave-uniform (one buffer resource a wave). kv_fp8: e4m3 bytes (element =
        byte) scaled by 1 / *k_scale or *v_scale, one dword a lane pair (e4m3_dword)."""
        x0 = bf_lo(w2)
        x1 = bf_hi(w2)
        ss = butterfly(x0 * x0 + x1 * x1, (1, 2, 4, 8, 16))
        rs = hw_rsq(ss * fx.Float32(1.0 / HD) + fx.Float32(PRE_EPS))
        isv = hh >= HQ + HKV
        isq = hh < HQ
        n0 = x0 * rs
        n1 = x1 * rs
        if const_expr(key.next_rope):
            c = pre["c"]
            sn = pre["sn"]
            r0 = n0 * c - n1 * sn
            r1 = n0 * sn + n1 * c
            n0 = r0
            n1 = r1
        o0 = isv.select(x0, n0)
        o1 = isv.select(x1, n1)
        row0 = (hh * HD) // 2 + p
        if isq:
            bo.buffer_store(bf16_pair(o0, o1), rsrc(q_out), (tt * QROWS) // 2 + row0)
        else:
            kv = hh - HQ - isv.select(fx.Int32(HKV), fx.Int32(0))
            # int64 slot_mapping: low word (-1 = padding)
            slot = pre["slot"]
            if const_expr(key.kv_fp8):
                # = inv_kv_scale's divide
                w8 = e4m3_dword(o0, o1, fx.Float32(1.0) / pre["sc"].bitcast(fx.Float32))
            if slot >= 0:
                eoff = fx.Int64(slot >> 4) * v_cache + fx.Int64(
                    (kv * 16 + (slot & 15)) * 128
                    + isv.select(fx.Int32(HD), fx.Int32(0))
                )
                if const_expr(key.kv_fp8):
                    st_if(p % 2 == 0, w8, k_cache + eoff, p // 2)
                else:
                    bo.buffer_store(
                        bf16_pair(o0, o1), rsrc(k_cache + eoff * fx.Int64(2)), p
                    )

    @traced
    def stage_qkv8_f1(q_ops, scratch, tag, health, tid, bid, lane, wave):
        """QKV half of the G -> QKV fold: poll xnf, load the P and Q K-eighths and run
        both MFMA passes (the accumulators stay in registers across the norm round)."""
        tid = fresh(tid)  # no cross-stage CSE of tid-derived offsets (S=16 spills)
        lane = fresh(lane)
        g = lane // 16
        k8 = bid % 8
        if tid < 32:
            mb_poll(
                tag,
                health,
                [(scratch + fx.Int64(lay["xnf"][0]), k8 * 32 + tid, 1)],
                REGION_IDS["xnf"],
            )
        gpu.barrier()
        t = fx.min(lane % 16, S - 1)
        xp_, xq_ = [], []
        for qq in range_constexpr(4):
            # the 64 lanes' units are contiguous (lanes with lane % 16 >= S re-read t = S - 1)
            o_ = ((((k8 * XQ8 + wave * KCH) // 128) * 4 + qq) * 4 * S + g * S + t) * 4
            xp_.append(ld_vec(scratch + fx.Int64(lay["xn"][0]), o_, 4, CM_DEV))
            xq_.append(ld_vec(scratch + fx.Int64(lay["xn2"][0]), o_, 4, CM_DEV))
        rocdl.sched_barrier(0)  # keep the x loads issued here, before the MFMA loop
        accp, accq = [], []
        for n in range_constexpr(NQT):
            ap_ = fx.Vector.filled(4, 0.0, fx.Float32)
            aq_ = fx.Vector.filled(4, 0.0, fx.Float32)
            for qq in range_constexpr(4):
                if const_expr(F8):
                    aop = f8_mma_operand(q_ops[n], qq, lane)
                else:
                    aop = q_ops[n][qq]
                aop = aop.bitcast(fx.BFloat16)
                ap_ = mfma_bf16(aop, xp_[qq].bitcast(fx.BFloat16), ap_)
                aq_ = mfma_bf16(aop, xq_[qq].bitcast(fx.BFloat16), aq_)
            accp.append(row_scale(ap_, q_ops[n], F8))
            accq.append(row_scale(aq_, q_ops[n], F8))
        return accp, accq

    @traced
    def stage_qkv8_f2(
        accp,
        accq,
        rsl,
        scratch,
        q_out,
        g_out,
        k_cache,
        v_cache,
        slots,
        cos_sin,
        pos,
        k_scale,
        v_scale,
        tag,
        health,
        tid,
        bid,
        lane,
        wave,
        red,
        own,
        post,
    ):
        """Combine r2 (accP + r1 accQ) per token (MFMA lane % 16 = token), then the
        K-eighth reduction, `post()` (stage G's tail) and the owners' finish."""
        tid = fresh(tid)
        lane = fresh(lane)
        k8 = bid % 8
        gq = bid // 8
        pre = fin_pre_s(slots, pos, k_scale, v_scale, bid, wave)
        tq = fx.min(lane % 16, S - 1)
        r1 = fx.ptr_load(rsl + tq)
        r2 = fx.ptr_load(rsl + (S + tq))
        for n in range_constexpr(NQT):
            acc = fx.Vector.from_elements(
                [r2 * (accp[n][i] + r1 * accq[n][i]) for i in range(4)], fx.Float32
            )
            fx.ptr_store(acc, red + ((wave * NQT + n) * 64 + lane) * 4)
        pre = fin_pre_v(pre, cos_sin, bid, tid, lane)
        gpu.barrier()
        SO = S // 8  # tokens an owner (t = k8 + 8 j)
        # qx [group][owner][src][n][row][j]: what an owner polls of one source is contiguous, and
        # so is what a producer's consecutive threads write
        for it_ in range_constexpr((NQT * 8 * S + THREADS - 1) // THREADS):
            e = tid + THREADS * it_
            if e < NQT * 8 * S:
                tt = e // (NQT * 8)
                n = (e // 8) % NQT
                rp = e % 8
                v = []
                for h2 in range_constexpr(2):
                    rr = 2 * rp + h2
                    s_ = fx.Float32(0.0)
                    for w in range_constexpr(WAVES):
                        s_ = s_ + fx.ptr_load(
                            red
                            + (((w * NQT + n) * 64 + 16 * (rr // 4) + tt) * 4 + rr % 4)
                        )
                    v.append(s_)
                if (tt % 8) == k8:
                    for h2 in range_constexpr(2):
                        fx.ptr_store(
                            v[h2], own + ((n * 16 + 2 * rp + h2) * SO + tt // 8)
                        )
                else:
                    for h2 in range_constexpr(2):
                        mb_put(
                            tag,
                            scratch + fx.Int64(lay["qx"][0]),
                            (
                                (((gq * 8 + tt % 8) * 8 + k8) * NQT + n) * 16
                                + 2 * rp
                                + h2
                            )
                            * SO
                            + tt // 8,
                            v[h2],
                        )
        gpu.barrier()
        post()
        # owner wave j: token tt = k8 + 8 j; lane p < 40 = (tile n = p / 8, row pair p % 8); a head's 32 pairs
        # are lanes 0 .. 31 (pair p of the head = lane p)
        if (tid < 64 * SO) & (lane < NQT * 8):
            j = tid // 64
            p = lane
            n = p // 8
            rp = p % 8
            tt = k8 + 8 * j
            specs, oks = [], []
            for src in range_constexpr(8):
                for h2 in range_constexpr(2):
                    specs.append(
                        (
                            scratch + fx.Int64(lay["qx"][0]),
                            ((((gq * 8 + k8) * 8 + src) * NQT + n) * 16 + 2 * rp + h2)
                            * SO
                            + j,
                            1,
                        )
                    )
                    oks.append(fx.Int32(src) != k8)
            got = mb_poll(tag, health, specs, REGION_IDS["qx"], oks=oks)
            tot = []
            for h2 in range_constexpr(2):
                s_ = fx.Float32(0.0)
                for src in range_constexpr(8):
                    mine = fx.ptr_load(own + ((n * 16 + 2 * rp + h2) * SO + j))
                    s_ = s_ + (fx.Int32(src) == k8).select(
                        mine, got[2 * src + h2][0].bitcast(fx.Float32)
                    )
                tot.append(s_)
            head = gq < NH
            tl = head.select(4 * gq + n, NQKVT + NH + NQT * (gq - NH) + n)
            tl = (head & (n == 4)).select(NQKVT + gq, tl)
            row = tl * 16 + 2 * rp
            w2 = bf16_pair(tot[0], tot[1])
            st_if(
                (row >= QKV_ROWS) & (row < QKVG_ROWS),
                w2,
                g_out,
                (tt * QROWS + row - QKV_ROWS) // 2,
            )
            if head & (p < 32):
                vllm_finish(w2, gq, tt, p, q_out, k_cache, v_cache, pre)

    # ------------------------------------------------------------ kernel
    @traced
    def front2(
        own_peer,
        bias_v,
        w13,
        w13s,
        w_pren,
        scratch,
        tag,
        health,
        rank,
        tid,
        lane,
        wave,
        rt,
        bid,
        rep: tuple = (),
    ):
        lgs_r = route_poll(own_peer, tag, health, lane, wave)
        stage_route(scratch, bias_v, lgs_r, tag, health, rank, tid, lane, wave, rt, bid)
        nu = uniform(fx.ptr_load(rt["nu"] + 0))
        t0 = bid * nu
        t1 = t0 + nu
        last = t1 - 1
        if const_expr(WBF):
            inf = bf_task(w13, rep, rt, t1, t0)
            q = [gu_step(lane, wave, inf, 0)]
            hv, wv = h_wait_issue(own_peer, w_pren, tag, health, tid, rank)
            return [q], hv, wv, t0, t1, last
        q = [gu_loads(w13, w13s, rt, t0, lane, wave, t0 < t1, rep)]
        hv, wv = h_wait_issue(own_peer, w_pren, tag, health, tid, rank)
        q = q + [
            gu_loads(w13, w13s, rt, t0 + d, lane, wave, (t0 + d) < t1, rep)
            for d in range(1, PF_GU)
        ]
        return q, hv, wv, t0, t1, last

    @traced
    def front_er(
        own_peer, bias_v, w_pren, scratch, tag, health, rank, tid, lane, wave, rt, bid
    ):
        """front2 at 16 rows with the routing on ER_NR CTAs: router ri routes tokens
        8 ri .. 8 ri + 7 (one a wave) and publishes their rid / rw; every CTA then waits for
        the h_raw flags and issues its h_raw loads before it polls the table. The first
        gate_up loads go out before the h norm (the caller)."""
        isr = (bid >= ER_CTA) & (bid < ER_CTA + ER_NR)
        lgs_r = route_poll(own_peer, tag, health, lane, wave, ok=isr)
        if isr:
            ri = bid - ER_CTA
            lg = [(ri == 0).select(lgs_r[0][i], lgs_r[1][i]) for i in range(4)]
            route_token_reg([wave + WAVES * ri], bias_v, [lg], tid, lane, rt)
            gpu.barrier()
            NPUB = WAVES * TOPK
            if tid < 2 * NPUB:
                pq = ri * NPUB + tid % NPUB
                v = fx.ptr_load(rt["rw"] + pq).bitcast(fx.Int32)
                v = (tid < NPUB).select(fx.ptr_load(rt["rid"] + pq), v)
                mb_put(
                    tag, scratch + fx.Int64(lay["rtab"][0]), (tid // NPUB) * P + pq, v
                )
        hv, wv = h_wait_issue(own_peer, w_pren, tag, health, tid, rank, sleep=ER_SLEEP)
        stage_route(scratch, bias_v, None, tag, health, rank, tid, lane, wave, rt, bid)
        nu = uniform(fx.ptr_load(rt["nu"] + 0))
        t0 = bid * nu
        t1 = t0 + nu
        last = t1 - 1
        return None, hv, wv, t0, t1, last

    # The kernel and its launcher. tl (a timeline buffer) and w13r .. eptab (expert replicas) are
    # part of the launch signature the decoder passes; this build does not read them. The fp32
    # row scales w_pre_s / w_pp_s / w_qkvg_s reach the kernel (wsc) in fp8 builds only.

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k3(
        attn_o: Int64,
        attn_g: Int64,
        stream_pre: Int64,
        w_o: Int64,
        alpha_a: Int64,
        beta_a: Int64,
        w_pffn: Int64,
        w_r: Int64,
        bias: Int64,
        w_pre: Int64,
        w_pren: Int64,
        w13: Int64,
        w13s: Int64,
        w2: Int64,
        w2s: Int64,
        w_post: Int64,
        w_pp: Int64,
        w_pff: Int64,
        alpha: Int64,
        beta: Int64,
        w_in: Int64,
        w_qkvg: Int64,
        stream_out: Int64,
        xn_out: Int64,
        part_out: Int64,
        q_out: Int64,
        g_out: Int64,
        k_cache: Int64,
        v_cache: Int64,
        slots: Int64,
        cos_sin: Int64,
        pos: Int64,
        k_scale: Int64,
        v_scale: Int64,
        scratch: Int64,
        epoch: Int64,
        health: Int64,
        tl: Int64,
        peer0: Int64,
        peer1: Int64,
        peer2: Int64,
        peer3: Int64,
        peer4: Int64,
        peer5: Int64,
        peer6: Int64,
        peer7: Int64,
        layer: Int32,
        rank: Int32,
        g_stride: Int32,
        w13r: Int64,
        w13sr: Int64,
        w2r: Int64,
        w2sr: Int64,
        eptab: Int64,
        wsc,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lane = tid % 64
        wave = tid // 64
        alloc = fx.SharedAllocator()
        alloc.allocate(Reserved)
        rl = alloc.allocate(RouteLds).peek()
        sl = alloc.allocate(StageLds)
        mid = alloc.allocate(MidLds).peek().s.ptr if NB else None
        sa, sc_, sd, se, sf = (
            sl.a_.peek(),
            sl.c_.peek(),
            sl.d_.peek(),
            sl.e_.peek(),
            sl.f_.peek(),
        )
        so, sq = sl.o_.peek(), sl.q_.peek()
        rt = {
            "rid": rl.rid.ptr,
            "rw": rl.rw.ptr,
            "uexp": rl.uexp.ptr,
            "kof": rl.kof.ptr,
            "nu": rl.nu.ptr,
            "sel": rl.sel.ptr,
            "plist": rl.plist.ptr,
            "pidx": rl.pidx.ptr,
            "np_": rl.np_.ptr,
            "rstd": rl.rstd.ptr,
            "rank": rank,
            "uslot": rl.uslot.ptr,
            "ssacc": rl.ssacc.ptr,
            "upk": rl.upk.ptr,
            "upn": rl.upn.ptr,
        }
        if const_expr(F8):
            WS.update(pre=wsc[0], pp=wsc[1], qkvg=wsc[2])
        rep13 = rep2 = ()
        if const_expr(PLAN):
            rt["emap"] = rl.emap.ptr
            rt["enc"] = rl.enc.ptr
        if const_expr(RING1):
            rt["uslot"] = rl.uslot2.ptr
            rep13 = (w13r, w13sr)
            rep2 = (w2r, w2sr)
        if const_expr(O_EARLY):  # non-split CTAs: o_proj tiles issued at the merge
            FA_HOOKS["pre_merge"] = (
                o_loads_if,
                bid >= SPLIT_CTAS,
                w_o,
                bid,
                lane,
                wave,
            )
        tok = rl.tok.ptr
        pl = [peer0, peer1, peer2, peer3, peer4, peer5, peer6, peer7]
        own_peer = sel_peer(pl, rank)
        # issued before the epoch is read: one entry round trip
        entry = None
        if FA is not None and FA.rec:
            entry = FA.entry_loads(attn_o, layer, tid, bid)
        ep = uniform(ld_i32(epoch, 0, CM_DEV))
        tag = (ep & 0x1FFFFFF) * 64 + layer + 1
        ao = None
        if const_expr(FA is not None):
            # attn_o is the fragment's descriptor; stage O polls the gated merged rows
            # (tagged pairs)
            attn_o, ao_t = FA.run(
                attn_o,
                tag,
                health,
                tid,
                bid,
                lane,
                wave,
                sl.fa_.peek(),
                gate=(attn_g, g_stride),
                entry=entry,
                epoch=ep if const_expr(entry is not None) else None,
            )
            ao = (ao_t, health)
        o_ops = o_loads(w_o, bid, lane, wave)
        stage_o(
            o_ops,
            attn_o,
            attn_g,
            g_stride,
            pl,
            tag,
            tid,
            bid,
            lane,
            wave,
            rank,
            so.y.ptr,
            so.red.ptr,
            ao,
        )
        stage_ab(
            own_peer,
            scratch,
            stream_pre,
            alpha_a,
            beta_a,
            w_pffn,
            tag,
            health,
            tid,
            bid,
            lane,
            pl,
            rank,
        )
        bias_v = stage_a(
            0,
            w_r,
            bias,
            w_pre,
            scratch,
            own_peer,
            pl,
            tag,
            health,
            tid,
            bid,
            lane,
            wave,
            rank,
            sa.x.ptr,
            sa.red.ptr,
            tok,
            (stream_pre, alpha_a, beta_a, w_pffn, rl.rs.ptr, mid) if NB else None,
        )
        if const_expr(ER):
            q, hv, wv, t0, t1, last = front_er(
                own_peer,
                bias_v,
                w_pren,
                scratch,
                tag,
                health,
                rank,
                tid,
                lane,
                wave,
                rt,
                bid,
            )
        else:
            q, hv, wv, t0, t1, last = front2(
                own_peer,
                bias_v,
                w13,
                w13s,
                w_pren,
                scratch,
                tag,
                health,
                rank,
                tid,
                lane,
                wave,
                rt,
                bid,
                rep13,
            )
        gu_ld = lambda t: gu_loads(w13, w13s, rt, t, lane, wave, t < t1, rep13)
        gu_st = (partial(bf_task, w13, rep13, rt, t1), partial(gu_step, lane, wave))
        need = None
        if const_expr(ER):
            # 16 rows: the h norm skips the tokens this CTA's tasks do not use, with
            # the first gate_up tile already in flight
            need = h_need(rt, t0, t1, lane)
            if const_expr(WBF):
                inf = gu_st[0](t0)
                q = [[gu_st[1](inf, 0)]]
            else:
                q = [gu_ld(t0 + d) for d in range(PF_GU)]
        load_h_norm(hv, wv, tid, lane, wave, sc_.h.ptr, tok, need)
        if const_expr(WBF):
            inf = gu_st[0](t0)
            q = [q[0] + [gu_st[1](inf, i) for i in range(1, GSTEPS)]]
        gu_c = lambda ops, t, i: gu_compute(
            ops, t, i, scratch, tag, rt, tid, lane, wave, sc_.h.ptr, sc_.red.ptr
        )
        if const_expr(WBF):
            gu_b = lambda ops, t, i, pf: gu_compute(
                ops,
                t,
                i,
                scratch,
                tag,
                rt,
                tid,
                lane,
                wave,
                sc_.h.ptr,
                sc_.red.ptr,
                gu_st,
            )
            task_ring_pf(gu_ld, gu_b, q, t0, fx.Int32(0), t1)
        else:
            task_ring(gu_ld, gu_c, q, t0, fx.Int32(0), t1, UNR)
        dn_ld = lambda t: dn_loads(
            w2, w2s, w_post, rt["uexp"], t, lane, wave, t < t1, rep=rep2
        )
        dn_st = (
            partial(bf_task, w2, rep2, rt, t1),
            partial(dn_step, w_post, lane, wave),
        )
        if const_expr(WBF):
            inf = dn_st[0](t0)
            dq = [dn_st[1](inf, 0)]
        else:
            dq = [dn_ld(t0)]
        gpu.barrier()
        u0 = t0 >> 8
        u1 = last >> 8
        dn_build_picks(rt, u0, u1, tid)
        load_ac(scratch, tag, health, rt, False, sd.a.ptr, tid)
        if const_expr(WBF):
            dq = [dq + [dn_st[1](inf, i) for i in range(1, DSTEPS)]]
        else:
            dq = dq + [dn_ld(t0 + d) for d in range(1, PF_DN)]
        if tid < 2 * S:
            fx.ptr_store(fx.Float32(0.0), rt["ssacc"] + tid)
        gpu.barrier()
        tsplit = fx.min(t1, (u0 + 1) << 8)
        span = (tsplit, t0, t1, bid)
        if const_expr(INSTREAM):
            if tid < W:  # wave w's peer (rank + w) % W, as two halves
                pq_ = sel_peer(pl, (rank + tid) & (W - 1))
                fx.ptr_store(fx.Int32(pq_ & 0xFFFFFFFF), sd.ptab.ptr + 2 * tid)
                fx.ptr_store(fx.Int32(pq_ >> 32), sd.ptab.ptr + (2 * tid + 1))
            span = (*span, sd.ptab.ptr, sd.zst.ptr)
        dn_cpf = lambda ops, t, i, pf: dn_compute_c(
            ops,
            t,
            i,
            pf,
            u0,
            scratch,
            tag,
            rt,
            tid,
            lane,
            wave,
            sd.a.ptr,
            sd.red.ptr,
            span,
            dn_st,
        )
        if const_expr(INSTREAM):
            dq, task, it = task_ring_pf(dn_ld, dn_cpf, dq, t0, fx.Int32(0), tsplit)
            if u1 != u0:  # u0's ss partials are complete: out before the second expert
                gpu.barrier()
                push_ss(tag, rt, 0, u0, t0, t1, bid, wave_peer(sd.ptab.ptr, wave), lane)
            dn_switch(scratch, tag, health, rt, tsplit, u0, u1, sd.a.ptr, tid)
            dq, task, it = task_ring_pf(dn_ld, dn_cpf, dq, task, it, t1)
            gpu.barrier()
            # the last task's staged rows and the last expert's ss partials ahead of the
            # post_expert_proj weights, then the fin
            n0_ = uniform(fx.ptr_load(rt["upn"] + 0))
            n1_ = uniform(fx.ptr_load(rt["upn"] + 1))
            pdw_ = wave_peer(sd.ptab.ptr, wave)
            push_staged(
                tag, rt, t1, it, u0, n0_, n1_, t0, t1, pdw_, sd.zst.ptr, lane, wave
            )
            hl = (u1 != u0).select(fx.Int32(1), fx.Int32(0))
            push_ss(tag, rt, hl, u0 + hl, t0, t1, bid, pdw_, lane)
            ppo = pp_loads(w_pp, bid, lane, wave)
            gpu.barrier()
            stage_fin(
                own_peer, part_out, tag, health, rt, tid, bid, lane, wave, se.z.ptr
            )
        else:
            dn_c = lambda ops, t, i: dn_cpf(ops, t, i, None)
            ring = task_ring_pf if WBF else lambda ld, c, *a: task_ring(ld, c, *a, UNR)
            dn_r = dn_cpf if WBF else dn_c
            dq, task, it = ring(dn_ld, dn_r, dq, t0, fx.Int32(0), tsplit)
            dn_switch(scratch, tag, health, rt, tsplit, u0, u1, sd.a.ptr, tid)
            ring(dn_ld, dn_r, dq, task, it, t1)
            gpu.barrier()
            # post_expert_proj weights in flight before the all-reduce wait (pp_early: before
            # the final stage's polls too)
            ppo = pp_loads(w_pp, bid, lane, wave)
            gpu.barrier()
            stage_final(scratch, part_out, tag, health, rt, tid, bid, lane, se.z.ptr)
            final_push(scratch, part_out, pl, tag, rt, tid, bid, lane, se.z.ptr, rank)
            ar_reduce(scratch, own_peer, tag, health, tid, bid, pl, rank)
        post_proj(
            ppo,
            scratch,
            own_peer,
            pl,
            tag,
            health,
            tid,
            bid,
            lane,
            wave,
            rank,
            sf.mm.ptr,
            sf.red.ptr,
        )
        if const_expr(not LAST):
            qo = q8_loads(w_qkvg, bid, lane, wave, 0, QPF)
        rsl = rl.rs.ptr
        gz = stage_g_f1(
            own_peer,
            scratch,
            w_pff,
            alpha,
            beta,
            w_in,
            tag,
            health,
            tid,
            bid,
            lane,
            mid,
        )
        tok_rstd2(
            scratch,
            "ssg4",
            tag,
            health,
            tid,
            lane,
            rsl,
            POST_EPS,
            PRE_EPS,
            bid,
            rsl + 2 * S,
            part=0 if LAST else 1,
        )
        if const_expr(LAST):
            stage_g_f2(stream_out, xn_out, tid, bid, rsl, *gz)
        else:
            qo = qo + q8_loads(w_qkvg, bid, lane, wave, QPF, NQT)
            accp, accq = stage_qkv8_f1(qo, scratch, tag, health, tid, bid, lane, wave)
            tok_rstd2(
                scratch,
                "ssg4",
                tag,
                health,
                tid,
                lane,
                rsl,
                POST_EPS,
                PRE_EPS,
                bid,
                rsl + 2 * S,
                part=2,
            )
            stage_qkv8_f2(
                accp,
                accq,
                rsl,
                scratch,
                q_out,
                g_out,
                k_cache,
                v_cache,
                slots,
                cos_sin,
                pos,
                k_scale,
                v_scale,
                tag,
                health,
                tid,
                bid,
                lane,
                wave,
                sq.red.ptr,
                sq.own.ptr,
                lambda: stage_g_f2(stream_out, xn_out, tid, bid, rsl, *gz),
            )
        if (bid == 0) & (tid < P):
            bo.buffer_store(
                fx.ptr_load(rt["rid"] + tid),
                rsrc(scratch + fx.Int64(lay["route"][0])),
                tid,
            )
            bo.buffer_store(
                fx.ptr_load(rt["rw"] + tid),
                rsrc(scratch + fx.Int64(lay["route"][0])),
                P + tid,
            )

    @flyc.jit
    def launch(
        attn_o: Int64,
        attn_g: Int64,
        stream_pre: Int64,
        w_o: Int64,
        alpha_a: Int64,
        beta_a: Int64,
        w_pffn: Int64,
        w_r: Int64,
        bias: Int64,
        w_pre: Int64,
        w_pren: Int64,
        w13: Int64,
        w13s: Int64,
        w2: Int64,
        w2s: Int64,
        w_post: Int64,
        w_pp: Int64,
        w_pff: Int64,
        alpha: Int64,
        beta: Int64,
        w_in: Int64,
        w_qkvg: Int64,
        stream_out: Int64,
        xn_out: Int64,
        part_out: Int64,
        q_out: Int64,
        g_out: Int64,
        k_cache: Int64,
        v_cache: Int64,
        slots: Int64,
        cos_sin: Int64,
        pos: Int64,
        k_scale: Int64,
        v_scale: Int64,
        scratch: Int64,
        epoch: Int64,
        health: Int64,
        tl: Int64,
        peer0: Int64,
        peer1: Int64,
        peer2: Int64,
        peer3: Int64,
        peer4: Int64,
        peer5: Int64,
        peer6: Int64,
        peer7: Int64,
        layer: Int32,
        rank: Int32,
        g_stride: Int32,
        w13r: Int64,
        w13sr: Int64,
        w2r: Int64,
        w2sr: Int64,
        eptab: Int64,
        w_pre_s: Int64,
        w_pp_s: Int64,
        w_qkvg_s: Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        _ = _KEYSTR
        k3(
            attn_o,
            attn_g,
            stream_pre,
            w_o,
            alpha_a,
            beta_a,
            w_pffn,
            w_r,
            bias,
            w_pre,
            w_pren,
            w13,
            w13s,
            w2,
            w2s,
            w_post,
            w_pp,
            w_pff,
            alpha,
            beta,
            w_in,
            w_qkvg,
            stream_out,
            xn_out,
            part_out,
            q_out,
            g_out,
            k_cache,
            v_cache,
            slots,
            cos_sin,
            pos,
            k_scale,
            v_scale,
            scratch,
            epoch,
            health,
            tl,
            peer0,
            peer1,
            peer2,
            peer3,
            peer4,
            peer5,
            peer6,
            peer7,
            layer,
            rank,
            g_stride,
            w13r,
            w13sr,
            w2r,
            w2sr,
            eptab,
            (w_pre_s, w_pp_s, w_qkvg_s) if F8 else (),
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    if NO_LSV or WBF:
        # The IR load/store vectorizer merges neighbouring kernel-argument loads into
        # 8-16 dword scalar tuples. Under the kernel's SGPR pressure those tuples are
        # spilled to VGPR lanes and read back with v_readlane, while single 2-dword
        # argument loads are instead re-issued next to their uses. That trade favours
        # the 8-row build; at 16 rows the re-issued loads sit on the critical path. The bf16
        # expert builds need the scalar registers at 16 rows too.
        launch.compile_hints["llvm_options"] = {
            **launch.compile_hints.get("llvm_options", {}),
            "amdgpu-load-store-vectorizer": False,
        }
    _BUILDS[key] = compiled_once(launch)
    return _BUILDS[key]


def build_vllm(
    S=8,
    W=8,
    next_rope=True,
    attn="",
    fp8=False,
    kv_fp8=False,
    ring1=0,
    bf16_row=0,
    last=False,
):
    """The K3 build vLLM launches for S rows (8 / 16) of a TP = EP = 8 group; next_rope: the next
    layer has RoPE; attn = "swa" / "full": this layer's verify attention fused at the head; fp8:
    e4m3 qkvg / pooler / unpooler weights with fp32 row scales (W8A16); kv_fp8: e4m3 KV cache;
    ring1: per-step placement onto copies of rank r + 1's experts; bf16_row: bf16 experts with
    this row stride (0: MXFP4); last: the model's last layer (only stream_out and part_out are written)."""
    assert W == 8 and S in (8, 16), (S, W)
    assert ring1 in (0, 1), ring1
    return Build(
        S=S,
        next_rope=bool(next_rope),
        attn=attn,
        fp8=bool(fp8),
        kv_fp8=bool(kv_fp8),
        ring1=int(ring1),
        bf16_row=int(bf16_row),
        last=bool(last),
    )

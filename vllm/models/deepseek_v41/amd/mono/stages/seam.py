# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/kernels/attn_pre.py (slice, gate, norm) and
# atom/models/deepseek_v41/mono/kernels/attn_post.py (the attention's TP reduce).
"""The mono layer's mHC seam stages, each a task table of a persistent launch
handing off through the tagged mailbox:

    slice   (160, 32 hidden columns x 4 streams each): the owed post folded into
            the residual (R_new, bf16 out), the collapsed layer input (mailbox
            LIN) and the partial mix projection / sum of squares (mailbox PMIX)
    gate    (S): the 160 partials -> post / comb (Sinkhorn) and the next pre
    norm    (S): the RMSNorm -> the bf16 row, handed to the caller's store
    reduce  (160): the FFN seam's attention output, the TP ranks' partials
            (pushed to every rank's ATTN region) summed in the all-reduce's
            order -> ``pend_lds``, where its slice reads it
    push    (160): a rank's partial given in memory (an attention vLLM ran)
            to every rank's ATTN region, ahead of the slice's reduce

Every elementwise step follows aiter's `mhc_fused_post_pre_delayed_rmsnorm`
rounding; the mix projection and the sums of squares, split-K reductions,
differ only in their split and order.
"""

import math

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from vllm.models.deepseek_v41.amd.mono.common.arch import GFX942
from vllm.models.deepseek_v41.amd.mono.common.mx import udiv, umod
from vllm.models.deepseek_v41.amd.mono.common.ops import (
    CM_DEV,
    batched_rounds,
    bf2_f32,
    bf16_pair,
    bf16_round,
    bf_hi,
    bf_lo,
    butterfly,
    hw_exp2,
    hw_rcp,
    hw_rsq,
    lane_gather,
    rsrc,
    sum_partials,
    traced,
    xshfl,
)
from vllm.models.deepseek_v41.amd.mono.common.plan import THREADS, WAVES, pair_layout
from vllm.models.deepseek_v41.amd.mono.common.sync import dense_poll, dense_put, preg
from vllm.models.deepseek_v41.amd.mono.stages.gemv import ld_bf, ld_f32, ld_vec, plus

HC = 4
HIDDEN = 5120
K_MIX = HC * HIDDEN
MIX = HC * (HC + 2)  # 24 projections: pre 4 | post 4 | comb 16
EPS = 1e-20
HC_EPS = 1e-6
SINKHORN = 20
POST_MULT = 2.0
LOG2E = 1.0 / math.log(2.0)

COLS = 32  # hidden columns a slice task
SLICES = HIDDEN // COLS  # 160
# The tokens a seam stage's mix pass takes, at most an MFMA's N: gfx942 takes
# two tiles at this width (the seam's ``red`` holds one tile at a time, so the
# LDS does not grow); the MoE's own ``stages.gemv.TILE`` is separate.
SEAM_TILE = 12 if GFX942 else 16


def token_tiles(s):
    """A step's tokens in seam mix passes: [(first token, tokens)]."""
    return [(t0, min(SEAM_TILE, s - t0)) for t0 in range(0, s, SEAM_TILE)]


KT = HC * COLS  # projection columns a slice task
RL_STRIDE = KT + 1  # odd LDS row stride of `rl` / `fl`: no bank conflicts
PART = MIX + 1  # a slice's partials a token: the mixes, then the sum of squares
GATE_BLOCK = 8  # slices a gate thread sums


def scratch_layout(tokens: int) -> dict[str, tuple[int, int]]:
    """Mailbox region -> (byte offset, bytes) of a seam; 8 B a pair."""
    pairs = {
        "lin": tokens * HIDDEN // 2,  # bf16 pairs
        "pmix": SLICES * tokens * PART,
    }
    return pair_layout(pairs.items())


def attn_part_bytes(tokens: int, tp: int) -> int:
    """ATTN's partials: `[source rank][token][hidden / 2]` bf16 pairs."""
    return tp * tokens * HIDDEN // 2 * 8


def attn_sum_off(tokens: int, tp: int) -> int:
    """The summed ATTN copy's byte offset in the peer part: past the partials."""
    return attn_part_bytes(tokens, tp)


def attn_peer_bytes(tokens: int, tp: int) -> int:
    """ATTN: the ranks' partials, plus (on gfx942) the rank-ordered sum of
    them (one copy a rank, folded and pushed by the owner of the columns)."""
    return attn_part_bytes(tokens, tp) + (tokens * HIDDEN // 2 * 8 if GFX942 else 0)


def attn_region_pair(src, t, s, col):
    return (src * s + t) * (HIDDEN // 2) + col // 2


def dense_pair(src, t, s, col):
    """Word of a tag-free region (`common.sync.dense_put`): `[source
    rank][16-column group][token][8 words]`, so the 8 lanes of a wo_b / down
    task and the next tokens' lanes push 512 B of contiguous lines."""
    return (
        src * s * (HIDDEN // 2)
        + udiv(col, 16) * (s * 8)
        + t * 8
        + udiv(umod(col, 16), 2)
    )


def attn_sum_pair(t, s, col):
    """The summed copy's pair of (token t, columns col .. + 1)."""
    return t * (HIDDEN // 2) + col // 2


def sum_quarter_cols(tp: int) -> int:
    """Hidden columns a rank owns in the all-reduce's fold."""
    return HIDDEN // tp


def sum_quarter_tasks(tp: int) -> int:
    """The fold's tasks of a rank's quarter: COLS columns a task."""
    return (HIDDEN // tp) // COLS


def fma(a, b, c):
    return fx.Float32(fmath.fma(a, b, c))


def sigmoid(z):
    """Triton's `tl.sigmoid`: 1 / (1 + exp2(-z log2(e)))."""
    return fx.Float32(1.0) / (fx.Float32(1.0) + hw_exp2(z * fx.Float32(-LOG2E)))


def lane_f32(v, src):
    return lane_gather(v.bitcast(fx.Int32), src).bitcast(fx.Float32)


def pend_value(c, t, col, cc):
    """The owed post's sublayer output at (token t, column col): read from
    `pend`, or where a caller staged it (`pend_lds`, `[token][32]` of this
    task's columns: a reduction it did first)."""
    if const_expr(c.get("pend_lds") is None):
        return ld_bf(c["args"]["pend"], t * HIDDEN + col)
    return fx.ptr_load(c["pend_lds"] + (t * COLS + cc))


# ---------------------------------------------------------------- slice
@traced
def slice_input(c, task, idx):
    """Thread `idx`'s pair of the layer input (token idx / 16, columns
    32 task + 2 (idx % 16) ..)."""
    s, rl = c["S"], c["rl"]
    a = c["args"]
    c0 = task * COLS
    if idx < s * COLS // 2:
        t = idx // (COLS // 2)
        cc = 2 * (idx % (COLS // 2))
        outs = []
        for d in range_constexpr(2):
            acc = fx.Float32(0.0)
            for h in range_constexpr(HC):
                rb = fx.ptr_load(rl + (rl_row(c, t) + h * COLS + cc + d))
                acc = acc + ld_f32(a["pre_in"], t * HC + h) * rb
            outs.append(acc)
        c["put_bf"](c["lin"], t * HIDDEN + c0 + cc, outs)


def rl_row(c, t):
    """Offset of row t of the LDS `rl` or `fl` (row stride `c["rls"]`)."""
    return t * c.get("rls", KT)


def fl_at(c, e):
    """Offset of element e of the flat `[MIX][KT]` fn weights in `fl`."""
    stride = c.get("rls", KT)
    return e if stride == KT else (e // KT) * stride + e % KT


def slice_at(c0, e):
    """Element e of a slice task at column c0: (token, stream, hidden column)."""
    return e // KT, (e % KT) // COLS, c0 + e % COLS


def slice_loads(c, c0, e):
    """Element e's loads of `stage_slice` (e clamped into the step's)."""
    a = c["args"]
    t, o, col = slice_at(c0, e)
    if const_expr(not c.get("fold", True)):
        return (ld_bf(a["res_in"], (t * HC + o) * HIDDEN + col),)
    r = [ld_bf(a["res_in"], (t * HC + h) * HIDDEN + col) for h in range(HC)]
    cm = [ld_f32(a["comb_in"], (t * HC + h) * HC + o) for h in range(HC)]
    return r, cm, ld_f32(a["post_in"], t * HC + o)


def slice_row(c, c0, e, got):
    """Element e of `stage_slice`'s R_new from `slice_loads`' values."""
    a = c["args"]
    t, o, col = slice_at(c0, e)
    if const_expr(not c.get("fold", True)):
        # a settled residual (no owed post): stream o as it arrives
        v = got[0]
    else:
        r, cm, post = got
        # aiter's mhc_fused_post_pre_delayed_rmsnorm: ((post x + c0 r0)
        # + c1 r1) + c2 r2, each product rounded, then fma(c3, r3, ..)
        v = post * pend_value(c, t, col, e % COLS) + (r[0] * cm[0])
        for h in range_constexpr(1, HC - 1):
            v = v + cm[h] * r[h]
        # bf16 R_new is what the collapse, the sums of squares and the
        # mix projection all read
        v = bf16_round(fma(cm[HC - 1], r[HC - 1], v))
    bo.buffer_store(v.to(fx.BFloat16), rsrc(a["res_out"]), (t * HC + o) * HIDDEN + col)
    fx.ptr_store(v, c["rl"] + (rl_row(c, t) + o * COLS + e % COLS))


@traced
def stage_slice(c, task):
    """R_new, the layer input and the partial projections of hidden columns
    32 task .. +32, all four streams, every token."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    rl, fl = c["rl"], c["fl"]
    a = c["args"]
    c0 = task * COLS
    batched_rounds(
        tid,
        s * KT,
        lambda e: slice_loads(c, c0, e),
        lambda e, got: slice_row(c, c0, e, got),
    )
    for i in range_constexpr((MIX * KT + THREADS - 1) // THREADS):
        e = tid + THREADS * i
        if e < MIX * KT:
            j = e // KT
            o = (e % KT) // COLS
            # the original's two bf16 MFMAs take fn as hi = bf16(fn) and lo =
            # bf16(fn - hi): their sum, exact in fp32, is the weight it applies
            f = ld_f32(a["hc_fn"], j * K_MIX + o * HIDDEN + c0 + e % COLS)
            hi = bf16_round(f)
            fx.ptr_store(hi + bf16_round(f - hi), fl + fl_at(c, e))
    gpu.barrier()
    # the layer input: bf16 R_new of the four streams by the incoming pre-mix,
    # products rounded, summed in order (the Triton collapse, no contraction);
    # two columns a thread, one bf16 pair a mailbox store
    for pas in range_constexpr(0, s * COLS // 2, THREADS):
        slice_input(c, task, plus(pas, tid))
    # sum of squares: token t on wave t % WAVES, two columns a lane
    for t in range_constexpr(s):
        if wave == t % WAVES:
            x0 = fx.ptr_load(rl + (rl_row(c, t) + 2 * lane))
            x1 = fx.ptr_load(rl + (rl_row(c, t) + 2 * lane + 1))
            sq = butterfly(x0 * x0 + x1 * x1, (32, 16, 8, 4, 2, 1))
            if lane == 0:
                c["put"](c["pmix"], (task * s + t) * PART + MIX, sq)
    # mixes: fp32 MFMA 16x16x4, A = fn rows (two 16-row tiles), B = R_new^T,
    # a token tile at a time
    for t0, n in token_tiles(s):
        slice_mix(c, task, t0, n)


@traced
def slice_mix(c, task, t0, n):
    """The mix projection partials of tokens t0 .. t0 + n (`stage_slice`)."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    rl, fl, red = c["rl"], c["fl"], c["red"]
    tok = plus(t0, fx.min(lane % 16, n - 1))
    kw = KT // WAVES
    cs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    for kk in range_constexpr(kw // 4):
        colk = wave * kw + lane // 16 + 4 * kk
        b = fx.ptr_load(rl + (rl_row(c, tok) + colk))
        for h in range_constexpr(2):
            row = h * 16 + lane % 16
            av = fx.ptr_load(fl + (rl_row(c, fx.min(row, MIX - 1)) + colk))
            av = (row < MIX).select(av, fx.Float32(0.0))
            ops = rocdl._split_mfma_operands([av, b, cs[h], 0, 0, 0])
            cs[h] = fx.Vector(rocdl.mfma_f32_16x16x4f32(T.vec(4, T.f32), *ops).result)
    for h in range_constexpr(2):
        fx.ptr_store(cs[h], red + ((wave * 2 + h) * 64 + lane) * 4)
    gpu.barrier()
    if tid < MIX * n:
        tl = tid // MIX
        t = plus(t0, tl)
        j = tid % MIX
        h = j // 16
        ln = 16 * ((j % 16) // 4) + tl
        tot = fx.Float32(0.0)
        for w in range_constexpr(WAVES):
            tot = tot + fx.ptr_load(red + (((w * 2 + h) * 64 + ln) * 4 + j % 4))
        c["put"](c["pmix"], (task * s + t) * PART + j, tot)
    gpu.barrier()


# ---------------------------------------------------------------- reduce + slice
QUAD = 4  # columns a thread of ``stage_reduce_slice`` (``stage_sum_quarter``)


# The slice/fold's columns a thread: 2, so a seam task's 4-rank poll +
# R_new/layer-input math spread over twice the threads; the per-column values
# and their order are the same (a 4 B / 8 B store instead of 8 B / 16 B).
def rquad(s: int, fused: bool = False) -> int:
    return 2 if (GFX942 and not fused and s * COLS // 2 <= THREADS) else 4


def word_list(v, pairs: int):
    return [v] if pairs == 1 else v


def fused_mixes(words):
    f = [w.bitcast(fx.Float32) for w in words]
    return [f[8 + 4 * h : 12 + 4 * h] for h in range(HC)], f[4:8], f[0:4]


@traced
def stage_fl(c, fs):
    """The fn weights `fs` (this thread's elements of `[MIX][KT]`) as bf16 hi +
    lo to the LDS `fl`."""
    tid = c["tid"]
    for i in range_constexpr(len(fs)):
        if tid + THREADS * i < MIX * KT:
            hi = bf16_round(fs[i])
            fx.ptr_store(
                hi + bf16_round(fs[i] - hi), c["fl"] + fl_at(c, tid + THREADS * i)
            )


@traced
def stage_reduce_slice(c, task, reduce=True, mix_all=True, summed=False, rest=True):
    """`stage_reduce` then `stage_slice` (fold), the same values (tuned
    builds; `reduce` False: K1's seam, its pend row for the TP partials). A
    thread takes four columns of a token through the TP sum (rank order), R_new
    of the four streams and the layer input in registers, every operand that
    does not depend on the partials (residual, mixes, fn weights) loaded before
    their poll: the layer input leaves as soon as the partials land."""
    s, tid, a = c["S"], c["tid"], c["args"]
    c0 = task * COLS
    fused = c.get("fused")
    dense = c.get("dense_own")
    rq = rquad(s, fused is not None)
    pairs = rq // 2
    n = s * COLS // rq
    assert n <= THREADS
    defer_fl = c.get("fast", False)
    early = reduce and c.get("early_fl", False) and not defer_fl
    if const_expr(not defer_fl):
        fs = []
        for i in range_constexpr(-(-MIX * KT // THREADS)):
            e = fx.min(tid + THREADS * i, MIX * KT - 1)
            j, o = e // KT, (e % KT) // COLS
            fs.append(ld_f32(a["hc_fn"], j * K_MIX + o * HIDDEN + c0 + e % COLS))
        # the fn weights as bf16 hi + lo (exact sum in fp32); with `early_fl`
        # staged while the TP partials are in flight
        if const_expr(early):
            stage_fl(c, fs)
    idx = fx.min(tid, n - 1)
    t = idx // (COLS // rq)
    col = c0 + rq * (idx % (COLS // rq))
    rw = [
        word_list(ld_vec(a["res_in"], ((t * HC + h) * HIDDEN + col) // 2, pairs), pairs)
        for h in range(HC)
    ]
    if const_expr(fused is not None):
        mspecs = [(fused["mix"], t * MIX + 2 * k, 2) for k in range(MIX // 2)]
        nred = c["d"].tp
        rspecs = [
            (fused["red"], attn_region_pair(src, t, s, col), 2) for src in range(nred)
        ]
        if tid < n:
            got = fused["poll"](rspecs + mspecs, nred + MIX // 2, True)
            mixes = fused_mixes([w for p in got[nred:] for w in p])
            reduce_slice_quad(
                c, task, t, col, got[:nred], rw, *mixes, out=fused["out"], rq=rq
            )
    else:
        cmv = [ld_vec(a["comb_in"], (t * HC + h) * HC, 4, True) for h in range(HC)]
        postv = ld_vec(a["post_in"], t * HC, 4, True)
        prev = ld_vec(a["pre_in"], t * HC, 4, True)
        if const_expr(reduce):
            if tid < n:
                if const_expr(dense is not None):
                    polled = dense_poll(
                        [
                            (dense, dense_pair(src, t, s, col), pairs)
                            for src in range(c["d"].tp)
                        ]
                    )
                else:
                    own = preg(
                        c["sym"], attn_sum_off(s, c["d"].tp) if summed else 0, "attn"
                    )
                    if const_expr(summed):
                        # the owner of these columns folded the four ranks' partials
                        # in rank order (`stage_sum_quarter`): one spec, no sum here
                        ws = [(own, attn_sum_pair(t, s, col), pairs)]
                    else:
                        ws = [
                            (own, attn_region_pair(src, t, s, col), pairs)
                            for src in range(c["d"].tp)
                        ]
                    polled = c["poll"](ws)
                # (rest=False banks the mix: `rl` is rebuilt from res_out in
                # `stage_slice_mix`, so this pass's rl LDS stores are dead)
                reduce_slice_quad(
                    c,
                    task,
                    t,
                    col,
                    polled,
                    rw,
                    cmv,
                    postv,
                    prev,
                    rl_out=rest,
                    rq=rq,
                )
        else:
            # K1: the owed post's sublayer output is the caller's ``pend`` row
            pw = word_list(ld_vec(a["pend"], (t * HIDDEN + col) // 2, pairs), pairs)
            if tid < n:
                reduce_slice_quad(
                    c, task, t, col, None, rw, cmv, postv, prev, pw, rq=rq
                )
    if const_expr(rest):
        if const_expr(defer_fl):
            # Load hc_fn after reduce_slice_quad so 6 KB/thread does not stall lin
            fs = []
            for i in range_constexpr(-(-MIX * KT // THREADS)):
                e = fx.min(tid + THREADS * i, MIX * KT - 1)
                j, o = e // KT, (e % KT) // COLS
                fs.append(ld_f32(a["hc_fn"], j * K_MIX + o * HIDDEN + c0 + e % COLS))
            stage_fl(c, fs)
        elif const_expr(not early):
            stage_fl(c, fs)
        gpu.barrier()
        slice_rest(c, task, mix_all)


@traced
def stage_slice_mix(c, task):
    """`slice_rest` of a slice task whose R_new a caller had to have early
    (`stage_reduce_slice(..., rest=False)`): the fn weights staged, `rl`
    rebuilt from `res_out` (the same bf16 bits the slice held), then the sums
    of squares and the mix projection -- nothing of this launch waits on it
    but the gate."""
    s, tid, a = c["S"], c["tid"], c["args"]
    c0 = task * COLS
    # this CTA's own res_out stores drained, visible to the other threads that
    # rebuild `rl` from them
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    n = s * HC * COLS
    for pas in range_constexpr(0, n, THREADS):
        u = plus(pas, tid)
        if u < n:
            t = u // (HC * COLS)
            o = (u // COLS) % HC
            cc = u % COLS
            v = ld_bf(a["res_out"], (t * HC + o) * HIDDEN + c0 + cc, CM_DEV)
            fx.ptr_store(v, c["rl"] + (rl_row(c, t) + o * COLS + cc))
    for i in range_constexpr(-(-MIX * KT // THREADS)):
        e = fx.min(tid + THREADS * i, MIX * KT - 1)
        j, o = e // KT, (e % KT) // COLS
        w = ld_f32(a["hc_fn"], j * K_MIX + o * HIDDEN + c0 + e % COLS)
        if tid + THREADS * i < MIX * KT:
            hi = bf16_round(w)
            fx.ptr_store(hi + bf16_round(w - hi), c["fl"] + fl_at(c, tid + THREADS * i))
    gpu.barrier()
    slice_rest(c, task, len(token_tiles(s)) <= 2)


@traced
def reduce_slice_quad(
    c, task, t, col, ws, rw, cmv, postv, prev, pw=None, out=None, rl_out=True, rq=QUAD
):
    """A thread's (token t, columns col .. col + 3) of `stage_reduce_slice`
    (`ws`: the TP partials' words; None: `pw`, the pend row's)."""
    rl, a = c["rl"], c["args"]
    pairs = rq // 2
    if const_expr(ws is None):
        assert pw is not None
        # one bf16 pair of the owed row (RQUAD = 2 columns)
        pend = [x for p in range(pairs) for x in bf2_f32(fx.Int32(pw[p]))]
    else:
        pend = []
        for p in range_constexpr(pairs):
            acc0, acc1 = bf2_f32(ws[0][p])
            for src in range_constexpr(1, len(ws)):
                lo, hi = bf2_f32(ws[src][p])
                acc0, acc1 = acc0 + lo, acc1 + hi
            pend += [bf16_round(acc0), bf16_round(acc1)]
    if const_expr(out is not None):
        w = [
            bf16_pair(pend[2 * m], pend[2 * m + 1]).bitcast(fx.Int32)
            for m in range(pairs)
        ]
        bo.buffer_store(
            fx.Vector.from_elements(w, fx.Int32), rsrc(out), (t * HIDDEN + col) // 2
        )
    cc = col - task * COLS
    r = [
        [x for q in range(pairs) for x in bf2_f32(fx.Int32(rw[h][q]))]
        for h in range(HC)
    ]
    rows = []
    for o in range_constexpr(HC):
        cm = [fx.Float32(cmv[h][o]) for h in range(HC)]
        post = fx.Float32(postv[o])
        vs = []
        for k in range_constexpr(rq):
            v = post * pend[k] + (r[0][k] * cm[0])
            for h in range_constexpr(1, HC - 1):
                v = v + cm[h] * r[h][k]
            v = bf16_round(fma(cm[HC - 1], r[HC - 1][k], v))
            if const_expr(rl_out):
                fx.ptr_store(v, rl + (rl_row(c, t) + o * COLS + cc + k))
            vs.append(v)
        w = [
            bf16_pair(vs[2 * m], vs[2 * m + 1]).bitcast(fx.Int32) for m in range(pairs)
        ]
        at = ((t * HC + o) * HIDDEN + col) // 2
        if const_expr(len(w) == 1):
            bo.buffer_store(w[0], rsrc(a["res_out"]), at)
        else:
            bo.buffer_store(
                fx.Vector.from_elements(w, fx.Int32), rsrc(a["res_out"]), at
            )
        rows.append(vs)
    outs = []
    for k in range_constexpr(rq):
        acc = fx.Float32(0.0)
        for h in range_constexpr(HC):
            acc = acc + fx.Float32(prev[h]) * rows[h][k]
        outs.append(acc)
    c["put_bf"](c["lin"], t * HIDDEN + col, outs)


@traced
def slice_rest(c, task, mix_all=True):
    """`stage_slice` past the layer input: the sums of squares and the mix
    projection partials (`fl` filled, `rl` complete). `mix_all` False: the
    mixes a token tile at a time (`slice_mix`), so a small LDS `red`."""
    s, lane, wave = c["S"], c["lane"], c["wave"]
    rl = c["rl"]
    for t in range_constexpr(s):
        if wave == t % WAVES:
            x0 = fx.ptr_load(rl + (rl_row(c, t) + 2 * lane))
            x1 = fx.ptr_load(rl + (rl_row(c, t) + 2 * lane + 1))
            sq = butterfly(x0 * x0 + x1 * x1, (32, 16, 8, 4, 2, 1))
            if lane == 0:
                c["put"](c["pmix"], (task * s + t) * PART + MIX, sq)
    if const_expr(mix_all):
        slice_mix_all(c, task)
    else:
        for t0, n in token_tiles(s):
            slice_mix(c, task, t0, n)


RED_TILE = WAVES * 2 * 64 * 4  # ``slice_mix``'s MFMA partials of a token tile


def red_words(s, tuned=False):
    """The seam's LDS `red`: `slice_mix`'s partials of a token tile, or
    (`tuned`) `slice_mix_all`'s of every token tile."""
    return RED_TILE * (len(token_tiles(s)) if tuned else 1)


@traced
def slice_mix_all(c, task):
    """`slice_mix` of every token tile, the same sums: all tiles' MFMAs, one
    barrier, then all tiles' wave sums (two barriers in all, not two a tile)."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    rl, fl, red = c["rl"], c["fl"], c["red"]
    kw = KT // WAVES
    tiles = token_tiles(s)
    for ti in range_constexpr(len(tiles)):
        t0, n = tiles[ti]
        tok = plus(t0, fx.min(lane % 16, n - 1))
        cs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
        for kk in range_constexpr(kw // 4):
            colk = wave * kw + lane // 16 + 4 * kk
            b = fx.ptr_load(rl + (rl_row(c, tok) + colk))
            for h in range_constexpr(2):
                row = h * 16 + lane % 16
                av = fx.ptr_load(fl + (rl_row(c, fx.min(row, MIX - 1)) + colk))
                av = (row < MIX).select(av, fx.Float32(0.0))
                ops = rocdl._split_mfma_operands([av, b, cs[h], 0, 0, 0])
                cs[h] = fx.Vector(
                    rocdl.mfma_f32_16x16x4f32(T.vec(4, T.f32), *ops).result
                )
        for h in range_constexpr(2):
            fx.ptr_store(
                cs[h], red + (ti * RED_TILE + ((wave * 2 + h) * 64 + lane) * 4)
            )
    gpu.barrier()
    # each tile's sums from its own RED_TILE slots: a tile is however many
    # tokens ``seam.token_tiles`` gives it (16 only on the gfx950 builds)
    for ti in range_constexpr(len(tiles)):
        t0, n = tiles[ti]
        total = MIX * n
        for pas in range_constexpr(0, total, THREADS):
            u = pas + tid
            if u < total:
                tl = u // MIX
                j = u % MIX
                t = plus(t0, tl)
                h = j // 16
                ln = 16 * ((j % 16) // 4) + tl
                tot = fx.Float32(0.0)
                for w in range_constexpr(WAVES):
                    tot = tot + fx.ptr_load(
                        red + (ti * RED_TILE + ((w * 2 + h) * 64 + ln) * 4 + j % 4)
                    )
                c["put"](c["pmix"], (task * s + t) * PART + j, tot)
    gpu.barrier()


# ---------------------------------------------------------------- gate
def _row(v, lane, q):
    """Comb lanes 8..23 hold `comb[r][c]` at lane 8 + 4 r + c: element q of
    the row."""
    return lane_f32(v, (lane - 8) // 4 * 4 + 8 + q)


def _col(v, lane, q):
    return lane_f32(v, 8 + 4 * q + (lane - 8) % 4)


def _perm(v, ctrl):
    x = v.bitcast(fx.Int32)
    return fx.Int32(update_dpp_i32(x, x, ctrl, 0xF, 0xF, False)).bitcast(fx.Float32)


def _rows(v, lane, dpp):
    """The four elements of this lane's comb row, in the sum's order. `dpp`: the
    comb on lanes 0..15 at lane 4 r + c, a row's elements lanes ^ 1 / 2 / 3, read by
    DPP (VALU latency) instead of ds_bpermute round trips. Each sum's two pairs are
    those of the lane-gather form with the operands of an add swapped: bit-exact."""
    if const_expr(dpp):
        return [v, _perm(v, 0xB1), _perm(v, 0x4E), _perm(v, 0x1B)]
    return [_row(v, lane, q) for q in range(4)]


def _cols(v, lane, dpp):
    """`_rows` for the column: lanes ^ 4 / 8 / 12 (row_ror 4 / 8 / 12)."""
    if const_expr(dpp):
        r4, r8, r12 = _perm(v, 0x124), _perm(v, 0x128), _perm(v, 0x12C)
        even = (lane % 8) < 4
        return [v, even.select(r12, r4), r8, even.select(r4, r12)]
    return [_col(v, lane, q) for q in range(4)]


@traced
def stage_gate(c, t):
    """Token t's 160 slices, in slice order, -> post / comb / next pre."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    red = c["red"]
    a = c["args"]
    groups = SLICES // GATE_BLOCK  # 20
    fmix = c.get("fmix")
    dpp = c.get("gate_dpp", False)
    if tid < groups * PART:
        g = tid // PART
        j = tid % PART
        vals = c["poll"](
            [
                (c["pmix"], ((g * GATE_BLOCK + k) * s + t) * PART + j, 1)
                for k in range(GATE_BLOCK)
            ]
        )
        acc = vals[0][0].bitcast(fx.Float32)
        for k in range_constexpr(1, GATE_BLOCK):
            acc = acc + vals[k][0].bitcast(fx.Float32)
        fx.ptr_store(acc, red + (g * PART + j))
    gpu.barrier()
    if wave == 0:
        j = fx.min(lane, MIX - 1)
        mix = fx.ptr_load(red + j)
        sq = fx.ptr_load(red + MIX)
        for g in range_constexpr(1, groups):
            mix = mix + fx.ptr_load(red + (g * PART + j))
            sq = sq + fx.ptr_load(red + (g * PART + MIX))
        sc = [ld_f32(a["hc_scale"], i) for i in range(3)]
        base = ld_f32(a["hc_base"], j)
        # aiter's mhc_fused_post_pre_delayed_rmsnorm reduce: one rstd =
        # rsq(fma(sum, 1/K, eps)), then each gate fma(mix rstd, scale, base)
        v = mix * hw_rsq(fma(sq, fx.Float32(1.0 / K_MIX), fx.Float32(EPS)))
        if const_expr(fmix is not None):
            pre_v = sigmoid(fma(v, sc[0], base)) + fx.Float32(HC_EPS)
            post_v = sigmoid(fma(v, sc[1], base)) * fx.Float32(POST_MULT)
            if lane < HC:
                bo.buffer_store(pre_v, rsrc(a["pre_out"]), t * HC + lane)
            if (lane >= HC) & (lane < 2 * HC):
                bo.buffer_store(post_v, rsrc(a["post_out"]), t * HC + lane - HC)
        else:
            if lane < HC:
                pre = sigmoid(fma(v, sc[0], base))
                bo.buffer_store(
                    pre + fx.Float32(HC_EPS), rsrc(a["pre_out"]), t * HC + lane
                )
            if (lane >= HC) & (lane < 2 * HC):
                post = sigmoid(fma(v, sc[1], base))
                bo.buffer_store(
                    post * fx.Float32(POST_MULT),
                    rsrc(a["post_out"]),
                    t * HC + lane - HC,
                )
        cv = fma(v, sc[2], base)
        if const_expr(c.get("fast", False)):
            # The comb 4x4 sits at lane 8 + 4r + c; move it to lane 16 + 4r + c
            # (one DPP row) so the Sinkhorn's row sums are a butterfly over lane
            # xors (1, 2) and its column sums one over (4, 8): the same summation
            # trees `_row`/`_col` gathered, so every value is bit-identical, while
            # the LDS lane gathers become DPP shuffles.
            cv = lane_f32(cv, fx.min(fx.max(lane - 8, 0), 63))
            # Triton's exp: exp2 of (x - max) log2(e)
            m = fx.max(cv, xshfl(cv, 1))
            m = fx.max(m, xshfl(m, 2))
            cv = hw_exp2((cv - m) * fx.Float32(LOG2E))
            # fast_dividef is x rcp(y); its first "+ eps" contracts into the fma
            acc = cv + xshfl(cv, 1)
            acc = acc + xshfl(acc, 2)
            cv = fma(cv, hw_rcp(acc), fx.Float32(HC_EPS))
            acc = cv + xshfl(cv, 4)
            acc = acc + xshfl(acc, 8)
            cv = cv * hw_rcp(acc + fx.Float32(HC_EPS))
            for _ in range_constexpr(SINKHORN - 1):
                acc = cv + xshfl(cv, 1)
                acc = acc + xshfl(acc, 2)
                cv = cv * hw_rcp(acc + fx.Float32(HC_EPS))
                acc = cv + xshfl(cv, 4)
                acc = acc + xshfl(acc, 8)
                cv = cv * hw_rcp(acc + fx.Float32(HC_EPS))
            comb = lane_f32(cv, fx.min(fx.max(lane + 8, 0), 63))
        else:
            if const_expr(dpp):
                cv = lane_f32(cv, lane % 16 + 8)
            row = _rows(cv, lane, dpp)
            # Triton's exp: exp2 of (x - max) log2(e)
            m = fx.max(fx.max(row[0], row[1]), fx.max(row[2], row[3]))
            cv = hw_exp2((cv - m) * fx.Float32(LOG2E))
            # fast_dividef is x rcp(y); its first "+ eps" contracts into the fma
            row = _rows(cv, lane, dpp)
            cv = fma(
                cv, hw_rcp((row[0] + row[1]) + (row[2] + row[3])), fx.Float32(HC_EPS)
            )
            col = _cols(cv, lane, dpp)
            cv = cv * hw_rcp(
                ((col[0] + col[1]) + (col[2] + col[3])) + fx.Float32(HC_EPS)
            )
            for _ in range_constexpr(SINKHORN - 1):
                row = _rows(cv, lane, dpp)
                cv = cv * hw_rcp(
                    ((row[0] + row[1]) + (row[2] + row[3])) + fx.Float32(HC_EPS)
                )
                col = _cols(cv, lane, dpp)
                cv = cv * hw_rcp(
                    ((col[0] + col[1]) + (col[2] + col[3])) + fx.Float32(HC_EPS)
                )
            if const_expr(dpp):
                cv = lane_f32(cv, (lane + 8) % 16)
            comb = cv
        if (lane >= 2 * HC) & (lane < MIX):
            bo.buffer_store(comb, rsrc(a["comb_out"]), t * HC * HC + lane - 2 * HC)
        if const_expr(fmix is not None):
            val = (lane < HC).select(pre_v, (lane < 2 * HC).select(post_v, comb))
            if lane < MIX:
                c["put"](fmix, t * MIX + lane, val)
    gpu.barrier()


# ---------------------------------------------------------------- norm
@traced
def stage_norm(c, t, store, tail_barrier=True):
    """Token t's RMSNorm (rstd = rsq(fma(sum, 1/H, eps)), bf16((x rstd) w));
    256 threads, 3 chunks of 8 at 8 t + 2048 c, each chunk's bf16 values handed
    to `store(t, col, ys, live)` by every thread (`live`: a thread's chunk
    in the row; threads 256.. mirror thread 255)."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    a = c["args"]
    tt = fx.min(tid, 255)
    mine = tid < 256
    cols = [tt * 8 + 2048 * ch for ch in range(3)]
    xs = []
    fast = c["tuned"] or c.get("fast", False)
    if const_expr(fast):
        # the norm weights in flight before the row's wait (they do not depend
        # on it), then the three chunks' pairs in one poll batch: one round trip
        at = [fx.min(cols[ch], HIDDEN - 8) for ch in range(3)]
        wv = [ld_vec(a["norm_w"], at[ch] // 2, 4) for ch in range(3)]
        # (16 B two-pair loads: 6 a batch, not 12; the same words)
        got2 = c["poll"](
            [
                (c["lin"], (t * HIDDEN + at[ch]) // 2 + 2 * h, 2)
                for ch in range(3)
                for h in range(2)
            ]
        )
        got = [[w] for pair in got2 for w in pair]
    for ch in range_constexpr(3):
        base = t * HIDDEN + fx.min(cols[ch], HIDDEN - 8)
        if const_expr(fast):
            words = got[4 * ch : 4 * ch + 4]
        else:
            words = c["poll"]([(c["lin"], base // 2 + k, 1) for k in range(4)])
        v = []
        for k in range_constexpr(4):
            v += [bf_lo(words[k][0]), bf_hi(words[k][0])]
        xs.append([(cols[ch] < HIDDEN).select(x, fx.Float32(0.0)) for x in v])
    acc = fx.Float32(0.0)
    for ch in range_constexpr(3):
        for x in xs[ch]:
            acc = acc + x * x
    acc = butterfly(acc, (1, 2, 4, 8, 16, 32))
    if (lane == 0) & mine:
        fx.ptr_store(acc, red + wave)
    gpu.barrier()
    tot = butterfly(fx.ptr_load(red + lane % 4), (1, 2))
    r = hw_rsq(fma(tot, fx.Float32(1.0 / HIDDEN), fx.Float32(EPS)))
    for ch in range_constexpr(3):
        col = fx.min(cols[ch], HIDDEN - 8)
        if const_expr(fast):
            nw = [f(fx.Int32(wv[ch][k])) for k in range(4) for f in (bf_lo, bf_hi)]
            ys = [bf16_round((xs[ch][j] * r) * nw[j]) for j in range(8)]
        else:
            ys = [
                bf16_round((xs[ch][j] * r) * ld_bf(a["norm_w"], col + j))
                for j in range(8)
            ]
        store(t, col, ys, mine & (cols[ch] < HIDDEN))
    if const_expr(tail_barrier):
        # (a caller that publishes next has the drain's barrier instead)
        gpu.barrier()


# ---------------------------------------------------------------- reduce
@traced
def stage_reduce(c, task):
    """The attention output at this slice's 32 columns: the TP ranks' partials
    in the all-reduce's order (`sum_partials`), in fp32 -> bf16 ->
    `pend_lds`."""
    s, tid = c["S"], c["tid"]
    for pas in range_constexpr(0, s * COLS // 2, THREADS):
        reduce_attn_pair(c, task, plus(pas, tid))
    gpu.barrier()


@traced
def reduce_attn_pair(c, task, idx):
    """Thread `idx`'s column pair of token idx / 16 (`stage_reduce`)."""
    s = c["S"]
    c0 = task * COLS
    if idx < s * COLS // 2:
        t = idx // (COLS // 2)
        col = c0 + 2 * (idx % (COLS // 2))
        own = preg(c["sym"], 0, "attn")
        acc0, acc1 = sum_partials(
            c["poll"],
            own,
            lambda src: attn_region_pair(src, t, s, col),
            c["d"].tp,
        )
        lds = c["pend_lds"] + (t * COLS + col - c0)
        fx.ptr_store(bf16_round(acc0), lds)
        fx.ptr_store(bf16_round(acc1), lds + 1)


@traced
def stage_sum_quarter(c, task, rank):
    """The all-reduce's fold, task `task` of the quarter `rank` owns (hidden
    columns `rank * HIDDEN/tp ..`, COLS a task): the four ranks' ATTN partials
    summed in fp32 in rank order 0 .. tp - 1 (the order `stage_reduce_slice`
    used to sum them in, so the bf16 values are the same) -> every rank's
    summed ATTN copy. Every rank pushes its partial to the owner of its columns
    only, so the exchange carries a quarter of the bytes of pushing it to all."""
    s, tid, tp = c["S"], c["tid"], c["d"].tp
    own = preg(c["sym"], 0, "attn")
    soff = attn_sum_off(s, tp)
    c0 = rank * (HIDDEN // tp) + task * COLS
    rq = rquad(s)
    pairs = rq // 2
    n = s * COLS // rq
    if tid < n:
        t = tid // (COLS // rq)
        col = c0 + rq * (tid % (COLS // rq))
        ws = c["poll"](
            [(own, attn_region_pair(src, t, s, col), pairs) for src in range(tp)]
        )
        vals = []
        for p in range_constexpr(pairs):
            acc0, acc1 = bf2_f32(ws[0][p])
            for src in range_constexpr(1, tp):
                lo, hi = bf2_f32(ws[src][p])
                acc0, acc1 = acc0 + lo, acc1 + hi
            vals += [bf16_round(acc0), bf16_round(acc1)]
        for p in range_constexpr(tp):
            c["put_bf"](
                preg(c["peer_addr"](p), soff, "attn"),
                2 * attn_sum_pair(t, s, col),
                vals,
            )


@traced
def stage_push(c, task, part):
    """This rank's attention partial (`part`: bf16 [S, HIDDEN], wo_b's
    unreduced output) at this slice's 32 columns, every token, to every rank's
    ATTN region: the pairs `stage_reduce` polls, as the bits vLLM wrote."""
    s, tid, tp = c["S"], c["tid"], c["d"].tp
    dense = c.get("dense_peers")
    for pas in range_constexpr(0, s * COLS // 2, THREADS):
        idx = plus(pas, tid)
        if idx < s * COLS // 2:
            t = idx // (COLS // 2)
            col = task * COLS + 2 * (idx % (COLS // 2))
            w = bo.buffer_load(
                rsrc(part), (t * HIDDEN + col) // 2, vec_width=1, dtype=T.i32
            )
            if const_expr(dense is not None):
                pair = dense_pair(c["rank"], t, s, col)
            else:
                pair = attn_region_pair(c["rank"], t, s, col)
            for p in range_constexpr(tp):
                if const_expr(dense is not None):
                    dense_put(dense[p], pair, [w])
                else:
                    c["put_words"](preg(c["peer_addr"](p), 0, "attn"), pair, [w])

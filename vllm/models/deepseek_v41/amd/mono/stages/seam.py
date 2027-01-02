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
    uniform,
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
    """ATTN: the ranks' partials, plus (on gfx942 TP4) the rank-ordered sum of
    them (one copy a rank, folded and pushed by the owner of the columns)."""
    return attn_part_bytes(tokens, tp) + (
        tokens * HIDDEN // 2 * 8 if GFX942 and tp == 4 else 0
    )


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


# K2's attention all-reduce as a reduce-scatter then an all-gather
# (`layer.attn_rsag`). wo_b task w (RS_ROWS hidden columns) belongs to rank
# w % tp: every rank pushes its partial of task w to that owner's RS region
# only; the owner sums the tp partials in rank order in fp32 (the sum
# `reduce_slice_quad` takes), rounds it to bf16 and pushes the bf16 pairs to
# every rank's AG region, which the slice tasks poll as their one source. A
# link carries 1 / tp of the partials each way instead of all of them (the
# transfer, not the hop, bounds the all-to-all push).
RS_ROWS = 16  # wo_b's task rows (``attention.plan.ROWS``)
RS_TASKS = HIDDEN // RS_ROWS  # 320


def rs_peer_bytes(tokens: int) -> int:
    """RS: `[source rank][owned task j (task = owner + tp j)][token][8 pairs]`:
    tp x RS_TASKS / tp tasks of 8 pairs a token."""
    return RS_TASKS * tokens * (RS_ROWS // 2) * 8


def ag_peer_bytes(tokens: int) -> int:
    """AG: one source's `dense_pair` layout, as tagged pairs."""
    return RS_TASKS * tokens * (RS_ROWS // 2) * 8


def rs_pair(src, j, t, s, rp, tp):
    return ((src * (RS_TASKS // tp) + j) * s + t) * (RS_ROWS // 2) + rp


@traced
def stage_rs_owner(c, j):
    """This rank's owned wo_b task j (task rank + tp j) of the attention
    all-reduce: thread u < 8 s takes token u // 8, pair u % 8; the tp ranks'
    partials polled in one batch, summed in rank order in fp32, rounded to bf16
    (as `reduce_slice_quad` rounds the sum) and pushed to every rank's AG
    region."""
    s, tid, tp = c["S"], c["tid"], c["d"].tp
    half = RS_ROWS // 2
    if tid < half * s:
        t = tid // half
        rp = tid % half
        rs = c["rs_own"]
        ws = c["poll"]([(rs, rs_pair(src, j, t, s, rp, tp), 1) for src in range(tp)])
        acc0, acc1 = bf2_f32(ws[0][0])
        for src in range_constexpr(1, tp):
            lo, hi = bf2_f32(ws[src][0])
            acc0, acc1 = acc0 + lo, acc1 + hi
        vs = [bf16_round(acc0), bf16_round(acc1)]
        at = 2 * dense_pair(0, t, s, RS_ROWS * (c["rank"] + tp * j) + 2 * rp)
        for p in range_constexpr(tp):
            c["put_bf"](c["ag_peers"][p], at, vs)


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


# The slice/fold's columns a thread on fast_256 builds: 2, so a seam task's
# poll + R_new/layer-input math spread over twice the threads; the per-column
# values and their order are the same (a 4 B / 8 B store instead of 8 B / 16 B).
def rquad(s: int, fused: bool = False, fast_256: bool = False) -> int:
    return 2 if (fast_256 and not fused and s * COLS // 2 <= THREADS) else 4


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
def stage_reduce_slice(c, task, reduce=True, all_tiles=None, summed=False, rest=True):
    """`stage_reduce` then `stage_slice` (fold), the same values (tuned
    builds; `reduce` False: K1's seam, its pend row for the TP partials). A
    thread takes four columns of a token through the TP sum (rank order), R_new
    of the four streams and the layer input in registers, every operand that
    does not depend on the partials (residual, mixes, fn weights) loaded before
    their poll: the layer input leaves as soon as the partials land."""
    s, tid, a = c["S"], c["tid"], c["args"]
    c0 = task * COLS
    fused = c.get("fused")
    # the TP partials' source: the tag-free ATTN region, the fast build's AG
    # region (`stage_rs_owner`), else the tagged ATTN region
    dense, ag = c.get("dense_own"), c.get("ag_own")
    assert dense is None or ag is None
    # read before any dynamic branch: FlyDSL carries every name used as a
    # method-call base inside a dynamic if / for (`c.get(...)` -> `c`) as scf
    # state, and `c` holds Mailbox.put, which has no IR values
    dense_err = c.get("dense_err")
    f256 = c.get("fast_256", False)
    rq = rquad(s, fused is not None, f256)
    pairs = rq // 2
    n = s * COLS // rq
    assert n <= THREADS
    defer_fl = f256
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
                        ],
                        err=dense_err,
                    )
                elif const_expr(ag is not None):
                    # the owners' bf16 sums (`stage_rs_owner`): one source,
                    # the all-reduce's values
                    polled = c["poll"]([(ag, dense_pair(0, t, s, col), pairs)])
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
        slice_rest(c, task, all_tiles)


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


def _k1_slice_at(s, tid, task):
    """A thread's (token, column) of K1's fold + slice of slice `task`: one
    column a thread (`stage_reduce_slice`'s are QUAD), a quarter of a
    quad's VALU work on the chain's first compute."""
    c0 = task * COLS
    n = s * COLS
    assert n <= THREADS
    idx = fx.min(tid, n - 1)
    return idx // COLS, c0 + idx % COLS


def fold_slice_loads_k1(s, tid, a, task):
    """K1's fused fold + slice (`stage_reduce_slice` with reduce False): slice
    `task`'s layer-input operands (residual, mixes, the pend row), issued
    first thing in the launch, ahead of the epoch's load (`layer._k1_body`),
    so the tag's wait is their wait too. A CTA without a slice task
    (`task` >= SLICES) reads through a zero-size buffer: no memory traffic."""
    live = task < SLICES
    nb = live.select(fx.Int64(0xFFFFFFFF), fx.Int64(0))
    t, col = _k1_slice_at(s, tid, fx.min(task, SLICES - 1))

    def ld(ptr, i, n, dtype):
        v = bo.buffer_load(rsrc(ptr, nb), i, vec_width=n, dtype=dtype)
        return fx.Vector(v) if n > 1 else v

    rw = [ld(a["res_in"], (t * HC + h) * HIDDEN + col, 1, T.bf16) for h in range(HC)]
    cmv = [ld(a["comb_in"], (t * HC + h) * HC, 4, T.f32) for h in range(HC)]
    postv = ld(a["post_in"], t * HC, 4, T.f32)
    prev = ld(a["pre_in"], t * HC, 4, T.f32)
    pw = ld(a["pend"], t * HIDDEN + col, 1, T.bf16)
    return rw, cmv, postv, prev, pw


def slice_fn_loads_k1(c, task):
    """Slice `task`'s fn weights (`stage_reduce_slice`'s), issued once the
    layer input's operands are out (a CTA without a slice task: masked)."""
    tid, a = c["tid"], c["args"]
    live = task < SLICES
    nb = live.select(fx.Int64(0xFFFFFFFF), fx.Int64(0))
    c0 = fx.min(task, SLICES - 1) * COLS
    fs = []
    for i in range_constexpr(-(-MIX * KT // THREADS)):
        e = fx.min(tid + THREADS * i, MIX * KT - 1)
        j, o = e // KT, (e % KT) // COLS
        at = j * K_MIX + o * HIDDEN + c0 + e % COLS
        fs.append(
            fx.Float32(
                bo.buffer_load(rsrc(a["hc_fn"], nb), at, vec_width=1, dtype=T.f32)
            )
        )
    return fs


@traced
def fold_slice_k1(c, task, ops):
    """K1's fold + slice of slice `task` on its operands (`fold_slice_loads_k1`):
    the layer input, the lin pairs (the norm's input) put. The same values
    as `stage_reduce_slice` with reduce False (`reduce_slice_quad`'s, a
    column a thread: an even column's lane puts its odd neighbour's too)."""
    s, tid, lane = c["S"], c["tid"], c["lane"]
    rl, a, put_bf, lin = c["rl"], c["args"], c["put_bf"], c["lin"]
    n = s * COLS
    t, col = _k1_slice_at(s, tid, task)
    cc = col - task * COLS
    if tid < n:
        rwv, cmv, postv, prev, pwv = ops
        r = [fx.Float32(fx.BFloat16(rwv[h])) for h in range(HC)]
        pend = fx.Float32(fx.BFloat16(pwv))
        rows = []
        for o in range_constexpr(HC):
            cm = [fx.Float32(cmv[h][o]) for h in range(HC)]
            post = fx.Float32(postv[o])
            v = post * pend + (r[0] * cm[0])
            for h in range_constexpr(1, HC - 1):
                v = v + cm[h] * r[h]
            v = bf16_round(fma(cm[HC - 1], r[HC - 1], v))
            fx.ptr_store(v, rl + (rl_row(c, t) + o * COLS + cc))
            rows.append(v)
        acc = fx.Float32(0.0)
        for h in range_constexpr(HC):
            acc = acc + fx.Float32(prev[h]) * rows[h]
        # (both lanes of a column pair are live: n is even)
        odd = [xshfl(v, 1) for v in rows]
        acc_odd = xshfl(acc, 1)
        if lane % 2 == 0:
            # the lin pair first: the norm CTAs poll it, the residual's
            # stores are only read past the launch
            put_bf(lin, t * HIDDEN + col, [acc, acc_odd])
            for o in range_constexpr(HC):
                bo.buffer_store(
                    bf16_pair(rows[o], odd[o]).bitcast(fx.Int32),
                    rsrc(a["res_out"]),
                    ((t * HC + o) * HIDDEN + col) // 2,
                )


@traced
def slice_tail_k1(c, task, fs):
    """K1's slice past the layer input: the fn weights (`slice_fn_loads_k1`)
    into LDS as `stage_reduce_slice` stores them, then `slice_rest`."""
    stage_fl(c, fs)
    gpu.barrier()
    slice_rest(c, task)


# The norm's sum of squares a row (``stage_norm``): thread tt (of 256) sums its
# 24 values (8 at 8 tt + 2048 ch, ch 0 .. 2) in order, then a butterfly over the
# 256 (64 lanes, then the 4 waves): one binary tree over the threads in order.
# Its level-2 nodes, a thread quad 4 j .. 4 j + 3 each, hold the columns of
# slices j, 64 + j and 128 + j (`SQ_TASKS` the chunk stride in slices).
SQ_TASKS = 2048 // COLS  # 64


def sq_lds_words(s):
    """`stage_reduce_slice_sq`'s LDS: `[token][quad thread][chunk][8]` f32."""
    return s * 4 * 3 * 8


@traced
def stage_reduce_slice_sq(c, task):
    """K2's `stage_reduce_slice` (the all-gathered sums, one token tile) that
    also hands out the norm's sum-of-squares partials. Task j < SQ_TASKS also
    takes slices 64 + j and 128 + j through the TP sum and the layer input
    (their outputs left to their own tasks): every column of norm threads
    4 j .. 4 j + 3, whose sums it takes in the norm's order and the quad's two
    butterfly levels -> NSQ (token, j). The 64 partials of a token in the
    remaining levels (a 64-lane butterfly) are the norm's sum, bit for bit
    (`moe.stage_router_sq`)."""
    s, tid, a = c["S"], c["tid"], c["args"]
    c0 = task * COLS
    n = s * COLS // QUAD
    assert 3 * n <= THREADS and 4 * s <= 64
    sqt = task < SQ_TASKS
    fs = []
    for i in range_constexpr(-(-MIX * KT // THREADS)):
        e = fx.min(tid + THREADS * i, MIX * KT - 1)
        j, o = e // KT, (e % KT) // COLS
        fs.append(ld_f32(a["hc_fn"], j * K_MIX + o * HIDDEN + c0 + e % COLS))
    # thread sel n + i: slice task + 64 sel's quad i (sel 0 this task's own)
    i3 = fx.min(tid, 3 * n - 1)
    sel = i3 // n
    idx = i3 - sel * n
    slc = task + SQ_TASKS * sel
    t = idx // (COLS // QUAD)
    q = idx % (COLS // QUAD)
    col = fx.min(slc, SLICES - 1) * COLS + QUAD * q
    live = (tid < n) | (sqt & (tid < 3 * n) & (slc < SLICES))
    rw = [ld_vec(a["res_in"], ((t * HC + h) * HIDDEN + col) // 2, 2) for h in range(HC)]
    cmv = [ld_vec(a["comb_in"], (t * HC + h) * HC, 4, True) for h in range(HC)]
    postv = ld_vec(a["post_in"], t * HC, 4, True)
    prev = ld_vec(a["pre_in"], t * HC, 4, True)
    sql, nsq, poll = c["sq_lds"], c["nsq"], c["poll"]
    if live:
        got = poll([(c["ag_own"], dense_pair(0, t, s, col), 2)])
        outs = reduce_slice_quad(
            c, task, t, col, got, rw, cmv, postv, prev, own=sel == 0
        )
        if sqt:
            # the values LIN carries (bf16), at norm thread 4 task + q // 2's
            # chunk sel
            at = ((t * 4 + q // 2) * 3 + sel) * 8 + 4 * (q % 2)
            for k in range_constexpr(QUAD):
                fx.ptr_store(bf16_round(outs[k]), sql + (at + k))
    # the partials first: the fn weights' split (every wave) after them, its
    # VALU no longer sharing the SIMDs with the TP sums
    gpu.barrier()
    if sqt & (tid < 4 * s):
        # lane 4 tq + u: norm thread 4 task + u of token tq (``stage_norm``'s
        # sum, its zeros past the row)
        tq = tid // 4
        u = tid % 4
        acc = fx.Float32(0.0)
        for ch in range_constexpr(3):
            for k in range_constexpr(8):
                x = fx.ptr_load(sql + (((tq * 4 + u) * 3 + ch) * 8 + k))
                if const_expr(ch == 2):
                    x = (task + 2 * SQ_TASKS < SLICES).select(x, fx.Float32(0.0))
                acc = acc + x * x
        acc = butterfly(acc, (1, 2))
        if u == 0:
            c["put"](nsq, tq * SQ_TASKS + task, acc)
    stage_fl(c, fs)
    gpu.barrier()
    slice_rest(c, task)


@traced
def reduce_slice_quad(
    c,
    task,
    t,
    col,
    ws,
    rw,
    cmv,
    postv,
    prev,
    pw=None,
    out=None,
    own=None,
    rl_out=True,
    rq=QUAD,
):
    """A thread's (token t, columns col .. col + 3) of `stage_reduce_slice`
    (`ws`: the TP partials' words; None: `pw`, the pend row's). `own` (a
    traced bool; `stage_reduce_slice_sq`): this task's own columns, whose
    outputs (R_new, the LDS rows, LIN) it stores; else the layer input only,
    for the caller. Returns the layer input's four f32 values."""
    rl, a = c["rl"], c["args"]
    pairs = rq // 2
    if const_expr(ws is None):
        assert pw is not None
        pend = [x for p in range(pairs) for x in bf2_f32(fx.Int32(pw[p]))]
    elif const_expr(len(ws) == 1):
        # the all-gathered sums (`stage_rs_owner` / `stage_sum_quarter`), bf16 already
        pend = [x for p in range(pairs) for x in bf2_f32(ws[0][p])]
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
            if const_expr(own is None and rl_out):
                fx.ptr_store(v, rl + (rl_row(c, t) + o * COLS + cc + k))
            vs.append(v)
        if const_expr(own is None):
            w = [
                bf16_pair(vs[2 * m], vs[2 * m + 1]).bitcast(fx.Int32)
                for m in range(pairs)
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
    if const_expr(own is None):
        c["put_bf"](c["lin"], t * HIDDEN + col, outs)
    else:
        lin, res_out = c["lin"], a["res_out"]
        # (fresh names in the traced branch: none of it is carried out)
        if own:
            c["put_bf"](lin, t * HIDDEN + col, outs)
            for oo in range_constexpr(HC):
                ro = rows[oo]
                for kk in range_constexpr(QUAD):
                    fx.ptr_store(ro[kk], rl + (rl_row(c, t) + oo * COLS + cc + kk))
                wo = [
                    bf16_pair(ro[2 * m], ro[2 * m + 1]).bitcast(fx.Int32)
                    for m in range(2)
                ]
                ato = ((t * HC + oo) * HIDDEN + col) // 2
                bo.buffer_store(
                    fx.Vector.from_elements(wo, fx.Int32), rsrc(res_out), ato
                )
    return outs


@traced
def slice_rest(c, task, all_tiles=None):
    """`stage_slice` past the layer input: the sums of squares and the mix
    projection partials (`fl` filled, `rl` complete). `all_tiles` False: the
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
    use_all = mix_all(s) if all_tiles is None else all_tiles
    if const_expr(use_all):
        slice_mix_all(c, task)
    else:
        # every tile's partials would not fit the LDS (gfx942): a tile at a
        # time, the same sums
        tiles = token_tiles(s) if c.get("fast_256", False) else mix_tiles(s)
        for t0, n in tiles:
            slice_mix(c, task, t0, n)


RED_TILE = WAVES * 2 * 64 * 4  # ``slice_mix``'s MFMA partials of a token tile
# The token tiles of the tuned slice's mix projection (``slice_mix_all``): an
# MFMA's N, whatever the GEMV passes' tile (``stages.gemv.TILE``, 6 on gfx942).
# A token's sums are the same in any tile and column.
MIX_TILE = 16
# gfx942's LDS a workgroup (64 KB; gfx950's 160 KB fits every width)
LDS_942 = 64 * 1024


def mix_tiles(s):
    """The tuned slice's mix projection token tiles: [(first token, tokens)]."""
    return [(t0, min(MIX_TILE, s - t0)) for t0 in range(0, s, MIX_TILE)]


def mix_all(s):
    """`slice_mix_all` (every mix tile's partials in LDS at once) at step width
    s: on gfx942 only while the seam's LDS (K2's, the largest: `red` for every
    tile, `rl`, `fl` and the pend rows `pl`) stays within its 64 KB."""
    if not GFX942:
        return True
    words = RED_TILE * len(mix_tiles(s)) + s * KT + MIX * KT + s * COLS
    return 4 * words < LDS_942


def red_words(s, tuned=False, fast_256=False):
    """The seam's LDS `red`: `slice_mix`'s partials of a token tile, or
    (`tuned`, where `mix_all`; `fast_256`, up to 2 tiles) `slice_mix_all`'s
    of every tile."""
    if fast_256:
        nt = len(token_tiles(s))
        return RED_TILE * (nt if nt <= 2 else 1)
    return RED_TILE * (len(mix_tiles(s)) if tuned and mix_all(s) else 1)


@traced
def slice_mix_all(c, task):
    """`slice_mix` of every token tile, the same sums: all tiles' MFMAs, one
    barrier, then all tiles' wave sums (two barriers in all, not two a tile)."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    rl, fl, red = c["rl"], c["fl"], c["red"]
    kw = KT // WAVES
    f256 = c.get("fast_256", False)
    tiles = token_tiles(s) if f256 else mix_tiles(s)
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
    if const_expr(f256):
        # each tile's sums from its own RED_TILE slots (`token_tiles`)
        for ti in range_constexpr(len(tiles)):
            t0, n = tiles[ti]
            total = MIX * n
            for pas in range_constexpr(0, total, THREADS):
                u = pas + tid
                if u < total:
                    tl2 = u // MIX
                    j2 = u % MIX
                    t2 = plus(t0, tl2)
                    h2 = j2 // 16
                    ln2 = 16 * ((j2 % 16) // 4) + tl2
                    tot2 = fx.Float32(0.0)
                    for w in range_constexpr(WAVES):
                        tot2 = tot2 + fx.ptr_load(
                            red
                            + (ti * RED_TILE + ((w * 2 + h2) * 64 + ln2) * 4 + j2 % 4)
                        )
                    c["put"](c["pmix"], (task * s + t2) * PART + j2, tot2)
    else:
        total = MIX * s
        for pas in range_constexpr(0, total, THREADS):
            u = pas + tid
            if u < total:
                ti = u // (MIX * MIX_TILE)
                loc = u % (MIX * MIX_TILE)
                tl = loc // MIX
                j = loc % MIX
                t = ti * MIX_TILE + tl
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
    f256 = c.get("fast_256", False)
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
        if const_expr(f256):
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
            sacc = cv + xshfl(cv, 1)
            sacc = sacc + xshfl(sacc, 2)
            cv = fma(cv, hw_rcp(sacc), fx.Float32(HC_EPS))
            sacc = cv + xshfl(cv, 4)
            sacc = sacc + xshfl(sacc, 8)
            cv = cv * hw_rcp(sacc + fx.Float32(HC_EPS))
            for _ in range_constexpr(SINKHORN - 1):
                sacc = cv + xshfl(cv, 1)
                sacc = sacc + xshfl(sacc, 2)
                cv = cv * hw_rcp(sacc + fx.Float32(HC_EPS))
                sacc = cv + xshfl(cv, 4)
                sacc = sacc + xshfl(sacc, 8)
                cv = cv * hw_rcp(sacc + fx.Float32(HC_EPS))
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


@traced
def stage_gate_k1(c, t):
    """`stage_gate` in K1 (no fused mix), bit for bit, its serial tail short:
    the scale / base weights (cold) issued before the partials' poll, and
    the comb matrix on lanes 16 + 4 r + c, one DPP row, so its row / column
    gathers are xor butterflies over lanes (1, 2) / (4, 8) on DPP instead of
    lane gathers through LDS. A lane's (x0 + x1) + (x2 + x3) is the same sum
    whichever of the four lanes forms it (an fp add or max commutes)."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    red = c["red"]
    a = c["args"]
    groups = SLICES // GATE_BLOCK  # 20
    assert c.get("fmix") is None
    is_comb = (lane >= 16) & (lane < 32)
    j = is_comb.select(lane - 8, fx.min(lane, MIX - 1))
    sc = [ld_f32(a["hc_scale"], i) for i in range(3)]
    base = ld_f32(a["hc_base"], j)
    if tid < groups * PART:
        g = tid // PART
        jj = tid % PART
        vals = c["poll"](
            [
                (c["pmix"], ((g * GATE_BLOCK + k) * s + t) * PART + jj, 1)
                for k in range(GATE_BLOCK)
            ]
        )
        acc = vals[0][0].bitcast(fx.Float32)
        for k in range_constexpr(1, GATE_BLOCK):
            acc = acc + vals[k][0].bitcast(fx.Float32)
        fx.ptr_store(acc, red + (g * PART + jj))
    gpu.barrier()
    if wave == 0:
        mix = fx.ptr_load(red + j)
        sq = fx.ptr_load(red + MIX)
        for g in range_constexpr(1, groups):
            mix = mix + fx.ptr_load(red + (g * PART + j))
            sq = sq + fx.ptr_load(red + (g * PART + MIX))
        v = mix * hw_rsq(fma(sq, fx.Float32(1.0 / K_MIX), fx.Float32(EPS)))
        if lane < HC:
            pre = sigmoid(fma(v, sc[0], base))
            bo.buffer_store(pre + fx.Float32(HC_EPS), rsrc(a["pre_out"]), t * HC + lane)
        if (lane >= HC) & (lane < 2 * HC):
            post = sigmoid(fma(v, sc[1], base))
            bo.buffer_store(
                post * fx.Float32(POST_MULT), rsrc(a["post_out"]), t * HC + lane - HC
            )
        cv = fma(v, sc[2], base)
        # Triton's exp: exp2 of (x - max) log2(e)
        m = butterfly(cv, (1, 2), fx.max)
        cv = hw_exp2((cv - m) * fx.Float32(LOG2E))
        # fast_dividef is x rcp(y); its first "+ eps" contracts into the fma
        cv = fma(cv, hw_rcp(butterfly(cv, (1, 2))), fx.Float32(HC_EPS))
        cv = cv * hw_rcp(butterfly(cv, (4, 8)) + fx.Float32(HC_EPS))
        for _ in range_constexpr(SINKHORN - 1):
            cv = cv * hw_rcp(butterfly(cv, (1, 2)) + fx.Float32(HC_EPS))
            cv = cv * hw_rcp(butterfly(cv, (4, 8)) + fx.Float32(HC_EPS))
        if is_comb:
            bo.buffer_store(cv, rsrc(a["comb_out"]), t * HC * HC + lane - 16)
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
    fast = c["tuned"] or c.get("fast_256", False)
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


def bf16_round_int(y):
    """`bf16_round` in integer steps (nearest even): the bits of LLVM's
    fptrunc for every value that is not a NaN. The fptrunc turns every NaN
    into 0x7FC00000, and this rounds a NaN's bits like a number's: a quiet NaN
    with a zero low half stays itself (a NaN as under the fptrunc, of other
    bits unless it is 0x7FC00000), and a NaN with low half bits can round to
    another NaN, an infinity or -0. A product of bf16 values and an rstd of
    their sums (IEEE-mode VALU) is never the latter: its NaNs are quiet with
    zero low halves."""
    b = y.bitcast(fx.Int32)
    return ((b + ((b >> 16) & 1) + fx.Int32(0x7FFF)) & fx.Int32(-65536)).bitcast(
        fx.Float32
    )


@traced
def stage_norm_sq(c, t, xq):
    """`stage_norm` (tuned) of token t without its rows (`layer._k2_sq`: the
    router makes its own), its quantization `xq(t, col, ys, live)` spread
    over every wave: the row's threads (waves 0 .. 3) poll the row and sum its
    squares in `stage_norm`'s order (the same rstd), their words through LDS
    (`fl`: no slice on a norm CTA); then waves 0 .. 3 hand on their chunks 0
    and 1, waves 4 .. 5 chunk 2 -- half the quantization a SIMD of waves 4 ..
    7 mirroring thread 255. The same values, bf16((x rstd) w)."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    a = c["args"]
    swave = uniform(wave)
    tt = fx.min(tid, 255)
    u = fx.max(fx.min(tid - 256, 127), 0)
    cols = [tt * 8 + 2048 * k for k in range(3)]
    at = [fx.min(cols[k], HIDDEN - 8) for k in range(3)]
    fl, poll, lin = c["fl"], c["poll"], c["lin"]
    # the norm weights in flight before the row's wait: chunk 0 (or 2 on
    # waves 4 ..) and chunk 1
    c0 = (swave >= 4).select(u * 8 + 4096, cols[0])
    wv0 = ld_vec(a["norm_w"], c0 // 2, 4)
    wv1 = ld_vec(a["norm_w"], cols[1] // 2, 4)
    if swave < 4:
        got = poll(
            [(lin, (t * HIDDEN + at[k]) // 2 + q, 2) for k in range(3) for q in (0, 2)]
        )
        xs = []
        for k in range_constexpr(3):
            words = got[2 * k] + got[2 * k + 1]
            fx.ptr_store(
                fx.Vector.from_elements(words, fx.Int32), fl + (1024 * k + tt * 4)
            )
            v = []
            for q in range_constexpr(4):
                v += [bf_lo(words[q]), bf_hi(words[q])]
            xs.append([(cols[k] < HIDDEN).select(x, fx.Float32(0.0)) for x in v])
        acc = fx.Float32(0.0)
        for k in range_constexpr(3):
            for x in xs[k]:
                acc = acc + x * x
        acc = butterfly(acc, (1, 2, 4, 8, 16, 32))
        if lane == 0:
            fx.ptr_store(acc, red + wave)
    gpu.barrier()
    tot = butterfly(fx.ptr_load(red + lane % 4), (1, 2))
    r = hw_rsq(fma(tot, fx.Float32(1.0 / HIDDEN), fx.Float32(EPS)))
    # the weights' loads (long done) waited on here, before any store of
    # this stage (no stamp ahead of it either): LLVM otherwise waits on a
    # chunk's weights past the chunk before's stores, the vmcnt counting
    # both in order -- a store round trip between the chunks
    rocdl.s_waitcnt(vmcnt=0)

    def chunk(k, i, wv):
        wd = fx.Vector(
            fx.ptr_load(
                fl + (1024 * k + i * 4), result_type=fx.Vector.make_type(4, fx.Int32)
            )
        )
        xs = [f(fx.Int32(wd[q])) for q in range(4) for f in (bf_lo, bf_hi)]
        nw = [f(fx.Int32(wv[q])) for q in range(4) for f in (bf_lo, bf_hi)]
        return [bf16_round_int((xs[j] * r) * nw[j]) for j in range(8)]

    # every chunk's values (their weights' loads waited on) before any
    # chunk's stores: a weight read past a store waits on the store's drain
    # (vmcnt counts both, in order)
    if swave < 4:
        ys = [chunk(0, tt, wv0), chunk(1, tt, wv1)]
        xq(t, cols[0], ys[0], True)
        xq(t, cols[1], ys[1], True)
    if swave >= 4:
        xq(t, u * 8 + 4096, chunk(2, u, wv0), tid - 256 < 128)


def _lane_f32(v, src_lane):
    """Lane `src_lane`'s f32 `v` (v_readlane: wave-uniform)."""
    bits = v.bitcast(fx.Int32)
    return fx.Int32(
        rocdl.readlane(T.i32, bits.ir_value(), fx.Int32(src_lane).ir_value())
    ).bitcast(fx.Float32)


def lane0_wave_sum(v):
    """Lane 0's `butterfly(v, (1, 2, 4, 8, 16, 32))`, wave-uniform: the row
    sums by DPP, then lane 0's last two levels from readlanes of the lanes it
    adds -- (lane 0 + lane 16) + (lane 32 + lane 48), its operands in its
    order, bit for bit (NaN payloads too) -- instead of two LDS shuffles."""
    v = butterfly(v, (1, 2, 4, 8))
    return (_lane_f32(v, 0) + _lane_f32(v, 16)) + (_lane_f32(v, 32) + _lane_f32(v, 48))


NORM_PARTS = 3  # `stage_norm_part`'s column chunks of a row: 2048 + 2048 + 1024
NORM_XC = 1024  # `stage_norm_part`'s chunk values in `fl`, past its norm weights


@traced
def stage_norm_part(c, t, ch, store):
    """`stage_norm` (tuned) of token t on one of NORM_PARTS CTAs: the whole
    row's sum of squares, in `stage_norm`'s order (the same rstd), then only
    chunk `ch`'s columns handed to `store`, 4 a thread over all 8 waves (8
    threads a 32-group) -- a third of the norm's quantization work a CTA, a
    sixth of it a wave. Waves 0 .. 3 (the row's threads) poll the row and
    stage the chunk's values in LDS; waves 4 .. 7 load the chunk's norm
    weights (a cold weight) and stage them in LDS (`fl`, unused on a CTA
    without a slice): a wave's loads complete in issue order, so on the
    polling waves a weight load issued first would hold up the poll's first
    round trip. `ch` may be a traced value."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    a = c["args"]
    tt = fx.min(tid, 255)
    swave = uniform(wave)
    cols = [tt * 8 + 2048 * k for k in range(3)]
    at = [fx.min(cols[k], HIDDEN - 8) for k in range(3)]
    nwl, poll, lin = c["fl"], c["poll"], c["lin"]
    xcl = nwl + NORM_XC
    # (a dynamic branch's body must not call a method of `c`: the rewriter
    # would carry the dict through the branch)
    if swave >= 4:
        u = fx.min(tid - 256, 255)
        wv = ld_vec(a["norm_w"], fx.min(u * 8 + 2048 * ch, HIDDEN - 8) // 2, 4)
        fx.ptr_store(fx.Vector(wv).bitcast(fx.Float32), nwl + u * 4)
    if swave < 4:
        # the row's 24 values a thread (chunk k's 8 at 8 k ..), zeros past
        # the row; a chunk's 4 pairs as two 16 B (two-pair) loads
        got = poll(
            [(lin, (t * HIDDEN + at[k]) // 2 + q, 2) for k in range(3) for q in (0, 2)]
        )
        xf = []
        for k in range_constexpr(3):
            words = got[2 * k] + got[2 * k + 1]
            v = []
            for q in range_constexpr(4):
                v += [bf_lo(words[q]), bf_hi(words[q])]
            xf += [(cols[k] < HIDDEN).select(x, fx.Float32(0.0)) for x in v]
        xs = [xf[8 * k : 8 * k + 8] for k in range(3)]
        acc = fx.Float32(0.0)
        for k in range_constexpr(3):
            for x in xs[k]:
                acc = acc + x * x
        acc = lane0_wave_sum(acc)
        if lane == 0:
            fx.ptr_store(acc, red + wave)
        xc = [
            (ch == 0).select(xs[0][j], (ch == 1).select(xs[1][j], xs[2][j]))
            for j in range(8)
        ]
        for h in range_constexpr(2):
            fx.ptr_store(
                fx.Vector.from_elements(xc[4 * h : 4 * h + 4], fx.Float32),
                xcl + tt * 8 + 4 * h,
            )
    gpu.barrier()
    # every thread: chunk columns 4 tid .. (the same values, rstd and weights)
    tot = butterfly(fx.ptr_load(red + lane % 4), (1, 2))
    r = hw_rsq(fma(tot, fx.Float32(1.0 / HIDDEN), fx.Float32(EPS)))
    xv = fx.Vector(
        fx.ptr_load(xcl + tid * 4, result_type=fx.Vector.make_type(4, fx.Float32))
    )
    nwv = fx.Vector(
        fx.ptr_load(nwl + tid * 2, result_type=fx.Vector.make_type(2, fx.Float32))
    ).bitcast(fx.Int32)
    nw = [f(fx.Int32(nwv[e])) for e in range(2) for f in (bf_lo, bf_hi)]
    ys = [bf16_round_int((xv[e] * r) * nw[e]) for e in range(4)]
    col4 = tid * 4 + 2048 * ch
    store(t, fx.min(col4, HIDDEN - 4), ys, col4 < HIDDEN)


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
    rq = rquad(s, False, True)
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

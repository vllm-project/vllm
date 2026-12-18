# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's sublayer boundaries inside the layer launch, on the boundary tasks
(CTAs 0 .. NRED - 1, 128 hidden columns each; a wave a token, two columns a
lane), and wo's GEMV with its all-reduce push.

`stage_attn_boundary`: the attention output's all-reduce (AR1, rank order,
bf16), `rms_norm` with post_attention_norm, the gated residual mix (fp32,
-> RES1) and ffn_norm -> the MoE input x (bf16 XBUF and its MXFP8 image XQ /
XQS, then XQF). `stage_ffn_boundary`: the shared expert's and the routed
experts' all-reduces (AR2, AR3), the shared expert's output norm, `rms_norm`
with post_ffn_norm, the residual mix (-> `res_out`, fp32) and the next
projection's norm (-> `out`, bf16). Every row-wide sum of squares is the
tasks' partials (MSQ*) summed in task order, so every task reads the same
rstd. The formulas are `ops/norm.py`'s."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import BLOCKS, THREADS, WAVES, row_sum
from vllm.models.ergo.amd.mono.common import copies as CP
from vllm.models.ergo.amd.mono.ops import (
    CM_DEV,
    bf16_pair,
    bf16_round,
    hw_rsq,
    ld,
    mfma_bf16,
    rsrc,
    traced,
    uniform,
    wave_sum,
    xred,
    xshfl,
)
from vllm.models.ergo.amd.mono.stages import allreduce as AR
from vllm.models.ergo.amd.mono.stages import gemv

H = L.HIDDEN
COLS = L.COLS
NRED = L.NRED


def token_passes(s):
    """Passes of a boundary task over s tokens, a wave a token."""
    return -(-s // WAVES)


def f32_of(w):
    return fx.Int32(w).bitcast(fx.Float32)


def _pair(a, b):
    return bf16_pair(a, b).bitcast(fx.Int32)


def _f2(addr, i):
    """fp32 elements i, i + 1 at `addr`."""
    v = ld(addr, i, fx.Float32, 2)
    return v[0], v[1]


# ---------------------------------------------------------------- MXFP8
def e8m0(amax):
    """The e8m0 code of ceil_pow2(amax / 448), at least 1 (amd-kernels'
    `quantize_mxfp8`, the stock MoE's activation quant)."""
    u = (amax * fx.Float32(1.0 / 448.0)).bitcast(fx.Int32)
    e = (u >> 23) & 255
    e = (((u & 0x7FFFFF) != 0) & (e < 255)).select(e + 1, e)
    return (e < 1).select(fx.Int32(1), e)


def fp8x2(a, b, code):
    """(a, b) / 2^(code - 127) as two e4m3 in the low 16 bits (RNE,
    saturating)."""
    ty = ir.VectorType.get([2], ir.IntegerType.get_signless(16))
    old = llvm.bitcast(ty, fx.Int32(0).ir_value())
    res = llvm.call_intrinsic(
        ty,
        "llvm.amdgcn.cvt.scalef32.pk.fp8.f32",
        [
            old,
            fx.Float32(a).ir_value(),
            fx.Float32(b).ir_value(),
            (code << 23).bitcast(fx.Float32).ir_value(),
            fx.Boolean(False).ir_value(),
        ],
        [],
        [],
    )
    return fx.Int32(llvm.bitcast(T.i32, res)) & 0xFFFF


# ---------------------------------------------------------------- wo
def o_loads(c, rg):
    """Wo rows 16 rg .. (K = CORE): this wave's weights."""
    return gemv.loads(c["lane"], c["wave"], c["args"]["w_o"], rg * L.ROWS, c["core"],
                      packed=c["packed"]["w_o"])  # fmt: skip


@traced
def stage_o(c, rg, ops):
    """Wo rows 16 rg .. on the core rows (LDS for s <= 16, L2 global above)
    -> bf16 partials -> every rank's AR1, this rank's slot."""
    s, tid, lane, wave, red, core = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["core"],
    )
    if fx.const_expr(s <= L.TILE_M):
        xrow = core + gemv.LDS_PAD
        accs = [gemv.mfmas(lane, wave, c["xl"], xrow, core, s, ops)]
    else:
        accs = gemv.mfmas_global_tiles(
            lane, wave, c["args"]["core"], core, 0, core, s, ops
        )
    for tm in range_constexpr(len(accs)):
        fx.ptr_store(accs[tm], red + (wave * 64 + lane) * 4)
        gpu.barrier()
        t_cnt = min(L.TILE_M, s - tm * L.TILE_M)
        if tid < t_cnt * (L.ROWS // 2):
            i = tid // (L.ROWS // 2)
            rp = tid % (L.ROWS // 2)
            v0 = bf16_round(row_sum(red, 2 * rp, i))
            v1 = bf16_round(row_sum(red, 2 * rp + 1, i))
            AR.push(c, "ar1", tm * L.TILE_M + i, rg * L.ROWS + 2 * rp, [v0, v1])
        gpu.barrier()


def o_issue(c):
    """The core rows (16 B a thread, when s <= 16) and this CTA's wo weights
    (rows 16 (bid + 256 j) ..), issued first: loads return in issue order, so
    a prefetch issued after them does not hold them back."""
    s, tid, core_k = c["S"], c["tid"], c["core"]
    if s <= L.TILE_M:
        words = s * core_k // 8
        core = [
            fx.Vector(
                bo.buffer_load(
                    rsrc(c["args"]["core"]),
                    fx.min(tid + 512 * i, words - 1) * 4,
                    vec_width=4,
                    dtype=T.i32,
                )
            )
            for i in range(-(-words // 512))
        ]
    else:
        core = []
    return core, [o_loads(c, c["bid"] + 256 * j) for j in range(2)]


# the CTAs that touch the next layer's wo: the highest ones, which poll nothing
# between their combine and the end of the launch
WO_TOUCH_CTAS = 32
LINE = 128  # an L2 line: one dword a line fills it


@traced
def touch_next_wo(c):
    """Load one dword of every L2 line of the next layer's wo slices that the
    CTAs on this CTA's XCD (`bid % 8` under round-robin dispatch) stream first
    in the next launch, so `o_issue` there reads them from L2. The XCD's
    `WO_TOUCH_CTAS / 8` touchers share its 32 slices; slice cc is wo rows
    16 (cc + 256 j) .., one contiguous span in the row-major and packed
    layouts alike."""
    bid, tid = c["bid"], c["tid"]
    per_xcd = WO_TOUCH_CTAS // 8
    each = BLOCKS // 8 // per_xcd
    k = (bid - (BLOCKS - WO_TOUCH_CTAS)) // 8
    row_bytes = c["core"] * 2
    lines = 16 * row_bytes // LINE
    acc = fx.Int32(0)
    for i in range_constexpr(each):
        cc = bid % 8 + 8 * (each * k + i)
        for j in range_constexpr(2):
            for q in range_constexpr(-(-lines // THREADS)):
                at = (
                    16 * (cc + 256 * j) * row_bytes
                    + fx.min(tid + THREADS * q, lines - 1) * LINE
                )
                acc = acc + ld(c["args"]["w_o_next"], at // 4)
    # keep the loads: a store that depends on them (to this CTA's sink word)
    if acc == fx.Int32(0x5EED5EED):
        ptr = fx.inttoptr(
            fx.Pointer[fx.Int32, fx.AddressSpace.Global, 4].ir_type,
            c["wsink"] + fx.Int64(bid) * fx.Int64(8),
        )
        fx.generic_store(ptr, acc)


@traced
def run_oproj(c, issued):
    """This CTA's wo tasks on the core rows (`o_issue`'s loads); fused on one
    LDS read and dual `red` buffer at s <= 16."""
    s, tid, bid, lane, wave, red, core_k = (
        c["S"],
        c["tid"],
        c["bid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["core"],
    )
    core, oops = issued
    if const_expr(s <= L.TILE_M):
        words = s * core_k // 8
        xrow = core_k + gemv.LDS_PAD
        for i in range_constexpr(len(core)):
            e = fx.min(tid + 512 * i, words - 1)
            if tid + 512 * i < words:
                fx.ptr_store(
                    core[i],
                    c["xl"] + (e // (core_k // 8) * xrow + e % (core_k // 8) * 8) // 2,
                )
        gpu.barrier()
        per, n = gemv.chunks(core_k)
        g = lane // L.ROWS
        t = fx.min(lane % L.ROWS, s - 1)
        acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
        acc1 = fx.Vector.filled(4, 0.0, fx.Float32)
        for i in range_constexpr(per):
            ch = wave + WAVES * i
            live = ch < n
            kk = fx.min(ch, n - 1) * gemv.KCH + g * 8
            for q in range_constexpr(4):
                xb = fx.Vector(
                    fx.ptr_load(
                        c["xl"] + (t * xrow + kk + 32 * q) // 2,
                        result_type=fx.Vector.make_type(4, fx.Int32),
                    )
                )
                if const_expr(gemv.const_live(per, n)):
                    xb = fx.Vector.from_elements(
                        [live.select(xb[d], fx.Int32(0)) for d in range(4)], fx.Int32
                    )
                xbf = xb.bitcast(fx.BFloat16)
                acc0 = mfma_bf16(oops[0][i][q].bitcast(fx.BFloat16), xbf, acc0)
                acc1 = mfma_bf16(oops[1][i][q].bitcast(fx.BFloat16), xbf, acc1)
        red_stride = WAVES * 64 * 4
        fx.ptr_store(acc0, red + (wave * 64 + lane) * 4)
        fx.ptr_store(acc1, red + (red_stride + (wave * 64 + lane) * 4))
        gpu.barrier()
        half_thr = s * (L.ROWS // 2)
        if tid < 2 * half_thr:
            j = tid // half_thr
            rem = tid % half_thr
            i, rp = rem // (L.ROWS // 2), rem % (L.ROWS // 2)
            rg = bid + 256 * j
            rptr = red + j * red_stride
            v0 = bf16_round(row_sum(rptr, 2 * rp, i))
            v1 = bf16_round(row_sum(rptr, 2 * rp + 1, i))
            AR.push(c, "ar1", i, rg * L.ROWS + 2 * rp, [v0, v1])
        gpu.barrier()
        return
    for j in range_constexpr(len(oops)):
        stage_o(c, bid + 256 * j, oops[j])


# ---------------------------------------------------------------- row sums
STAT_SLOTS = 12  # a (task, token)'s partial sums in a STAT region


@traced
def _put_stats(c, region, j, t, mine, vals):
    """This task's partial sums `vals` of token t (each over the wave's 128
    columns) -> STAT pairs (j, t)."""
    sums = [wave_sum(v) for v in vals]
    if mine & (c["lane"] == 0):
        # two pairs a store: a buffer store carries at most 4 dwords
        for q in range_constexpr(0, len(sums), 2):
            c["put_words"](
                region,
                (j * c["S"] + t) * STAT_SLOTS + q,
                [x.bitcast(fx.Int32) for x in sums[q : q + 2]],
            )


def folds(c):
    """At two-shot widths the row sums come from the second shot's sums and
    go to every rank with them (`push_stats` from the column owner's task, or
    each owner unit's own entry under `spreads`): no separate stats round."""
    return AR.two_shot(c["S"])


def spreads(c):
    """TPX at two-shot widths: the FFN boundary's second shot of this rank's
    own columns runs as (token, 128-column chunk) units over every boundary
    task (`_owner_units`), each unit pushing its own row sums."""
    return c["tpx"] and folds(c)


@traced
def _stage_stats(c, t, mine, vals):
    """`_put_stats`' sums of token t -> LDS `red` `[t][STAT_SLOTS]`."""
    sums = [wave_sum(v) for v in vals]
    if mine & (c["lane"] == 0):
        for q in range_constexpr(len(sums)):
            fx.ptr_store(sums[q], c["red"] + (t * STAT_SLOTS + q))


@traced
def push_stats(c, region, j, nv):
    """The owner task j's staged sums -> STAT pairs (j, t) of every rank's
    peer region `region`, wave p < TP to rank p (one descriptor a wave)."""
    s, lane = c["S"], c["lane"]
    gpu.barrier()
    mine = j * COLS // (H // c["tp"]) == c["rank"]
    if const_expr(c["tp"] < WAVES):
        mine = mine & (c["wave"] < c["tp"])
    if mine:
        npr = nv // 2
        peer = AR._peer_at(c["peer"][region], uniform(c["wave"]), c["tp"])
        for it in range_constexpr(-(-s * npr // 64)):
            e = lane + 64 * it
            if e < s * npr:
                t, q = e // npr, 2 * (e % npr)
                v = [fx.ptr_load(c["red"] + (t * STAT_SLOTS + q + d)) for d in range(2)]
                c["put_words"](
                    peer,
                    (j * s + t) * STAT_SLOTS + q,
                    [x.bitcast(fx.Int32) for x in v],
                )


@traced
def load_stats(c, region, nv):
    """Every boundary task's `nv` partial sums of each token -> their totals
    in LDS `stats` `[token][STAT_SLOTS]`, a lane a task, summed over the wave in
    one fixed order (the same on every task)."""
    s, lane, wave = c["S"], c["lane"], c["wave"]
    for p in range_constexpr(token_passes(s)):
        t = wave + WAVES * p
        if t < s:
            got = c["poll_masked"](
                [
                    (region, (lane * s + t) * STAT_SLOTS + q, min(2, nv - q))
                    for q in range(0, nv, 2)
                ]
            )
            for v in range_constexpr(nv):
                tot = wave_sum(f32_of(got[v // 2][v % 2]))
                if lane == 0:
                    fx.ptr_store(tot, c["stats"] + (t * STAT_SLOTS + v))
    gpu.barrier()


def _stat(c, t, v):
    return fx.ptr_load(c["stats"] + (t * STAT_SLOTS + v))


def _rsq(c, ssq):
    return hw_rsq(ssq * fx.Float32(1.0 / H) + fx.Float32(c["eps"]))


def _reduce_passes(c, regions, col, own_sums=False):
    """Every token pass's `regions` words in one `AR.reduce_many` ->
    `[pass][region]` (lo, hi)."""
    s, tid = c["S"], c["tid"]
    items = []
    for p in range(token_passes(s)):
        tt = tid // 64 + WAVES * p
        items += [(r, fx.min(tt, s - 1), col, tt < s) for r in regions]
    got = AR.reduce_many(c, items, own_sums)
    n = len(regions)
    return [got[p * n : (p + 1) * n] for p in range(token_passes(s))]


# ---------------------------------------------------------------- after attention
@traced
def stage_attn_boundary(c, j):
    """Columns 128 j .. (module docstring): AR1 -> branch b; one hand-off of
    the row sums that give both norms: with P = bc1 pw, Q = rc1 residual and
    z = r1 P b + Q, sum z^2 = r1^2 sum (P b)^2 + 2 r1 sum P b Q + sum Q^2; z ->
    RES1; x = bf16(z r2 ffn_w) -> XBUF, XQ, XQS; then XQF pair j."""
    s, tid, lane = c["S"], c["tid"], c["lane"]
    a = c["args"]
    np_ = token_passes(s)
    col = j * COLS + 2 * lane
    pw0, pw1 = _f2(a["post_attn_w"], col)
    bc0, bc1 = _f2(a["attn_bc"], col)
    rc0, rc1 = _f2(a["attn_rc"], col)
    p0, p1 = bc0 * pw0, bc1 * pw1
    br = []
    got = _reduce_passes(c, ("ar1",), col)
    for p in range_constexpr(np_):
        tt = tid // 64 + WAVES * p
        t = fx.min(tt, s - 1)
        x0, x1 = _f2(a["residual"], t * H + col)
        lo, hi = got[p][0]
        b0, b1 = bf16_round(lo), bf16_round(hi)
        q0, q1 = rc0 * x0, rc1 * x1
        br.append((b0, b1, x0, x1))
        sums = [b0 * b0 + b1 * b1, p0 * p0 * b0 * b0 + p1 * p1 * b1 * b1,
                p0 * b0 * q0 + p1 * b1 * q1, q0 * q0 + q1 * q1]  # fmt: skip
        if const_expr(folds(c)):
            _stage_stats(c, t, tt < s, sums)
        else:
            _put_stats(c, c["stat1"], j, t, tt < s, sums)
    if const_expr(folds(c)):
        push_stats(c, "st1", j, 4)
    load_stats(c, c["peer"]["st1_own"] if folds(c) else c["stat1"], 4)
    fw0, fw1 = _f2(a["ffn_w"], col)
    for p in range_constexpr(np_):
        tt = tid // 64 + WAVES * p
        t = fx.min(tt, s - 1)
        r1 = _rsq(c, _stat(c, t, 0))
        r2 = _rsq(
            c,
            r1 * r1 * _stat(c, t, 1)
            + fx.Float32(2.0) * r1 * _stat(c, t, 2)
            + _stat(c, t, 3),
        )
        b0, b1, x0, x1 = br[p]
        z0 = bc0 * (b0 * r1 * pw0) + rc0 * x0
        z1 = bc1 * (b1 * r1 * pw1) + rc1 * x1
        y0, y1 = bf16_round(z0 * r2 * fw0), bf16_round(z1 * r2 * fw1)
        # the MXFP8 block of 32 columns: 16 lanes
        amax = fx.max(fx.Float32(fmath.absf(y0)), fx.Float32(fmath.absf(y1)))
        for off in range_constexpr(4):
            amax = xred(amax, 1 << off, fx.max)
        code = e8m0(amax)
        h = fp8x2(y0, y1, code)
        word = h | (xshfl(h, 1) << 16)
        # the task's four block codes (lanes 0, 16, 32, 48) in one word, lane 0
        c16 = xshfl(code, 16)
        codes = code | (c16 << 8) | (xshfl(code, 32) << 16) | (xshfl(c16, 32) << 24)
        if tt < s:
            # device scope where other tasks' owner units read it (`_owner_unit`):
            # XQF's publish orders it before the FFN, so before those units
            bo.buffer_store(
                fx.Vector.from_elements([z0, z1], fx.Float32),
                rsrc(c["res1"]),
                t * H + col,
                cache_modifier=CM_DEV if spreads(c) else 0,
            )
            bo.buffer_store(
                _pair(y0, y1),
                rsrc(c["xbuf"]),
                (t * H + col) // 2,
                cache_modifier=CM_DEV,
            )
            if lane % 2 == 0:
                bo.buffer_store(
                    word, rsrc(c["xq"]), (t * H + col) // 4, cache_modifier=CM_DEV
                )
            if lane == 0:
                bo.buffer_store(
                    codes, rsrc(c["xqs"]), t * (H // 128) + j, cache_modifier=CM_DEV
                )
    CP.publish(c, "xqf", j)


@traced
def wait_x(c):
    """Every boundary task's XQF: x (XBUF, XQ, XQS) is complete."""
    if c["tid"] < NRED:
        c["poll"]([(CP.mine(c, "xqf"), c["tid"], 1)])
    gpu.barrier()


# ---------------------------------------------------------------- after the FFN
def _ffn_weights(a, col):
    """The FFN boundary's per-column weights at columns col, col + 1:
    shared_scale, post_ffn_w, ffn_bc, ffn_rc."""
    return [_f2(a[n], col) for n in ("shared_scale", "post_ffn_w", "ffn_bc", "ffn_rc")]


def _ffn_terms(w, s0, s1, g0, g1, x0, x1):
    """A lane's ten terms of the FFN boundary's row sums (`stage_ffn_boundary`)
    from the bf16 shared and routed sums and RES1."""
    (ss0, ss1), (pw0, pw1), (bc0, bc1), (rc0, rc1) = w
    p0, p1 = bc0 * pw0, bc1 * pw1
    n0, n1 = s0 * ss0, s1 * ss1
    q0, q1 = rc0 * x0, rc1 * x1
    pp0, pp1 = p0 * p0, p1 * p1
    return [s0 * s0 + s1 * s1, g0 * g0 + g1 * g1, g0 * n0 + g1 * n1,
            n0 * n0 + n1 * n1, pp0 * g0 * g0 + pp1 * g1 * g1,
            pp0 * g0 * n0 + pp1 * g1 * n1, pp0 * n0 * n0 + pp1 * n1 * n1,
            p0 * q0 * g0 + p1 * q1 * g1, p0 * q0 * n0 + p1 * q1 * n1,
            q0 * q0 + q1 * q1]  # fmt: skip


@traced
def _push_stat_entry(c, j, t, terms, rot):
    """A wave's row-sum entry (task j, token t) from its lanes' `terms` ->
    every rank's ST2 pairs (j, t) (`load_stats`), in rank order rotated by
    `rot`: one uniform descriptor a rank, a lane a pair."""
    tot = [wave_sum(v) for v in terms]
    q = fx.min(c["lane"], len(tot) // 2 - 1)
    lo, hi = tot[0], tot[1]
    for k in range_constexpr(1, len(tot) // 2):
        lo = (q == k).select(tot[2 * k], lo)
        hi = (q == k).select(tot[2 * k + 1], hi)
    if c["lane"] < len(tot) // 2:
        _put_stat_pair(c, j, t, q, lo, hi, rot)


@traced
def _put_stat_pair(c, j, t, q, lo, hi, rot):
    s, tp, rank = c["S"], c["tp"], c["rank"]
    for k in range_constexpr(tp):
        c["put_words"](
            AR._peer_at(c["peer"]["st2"], (rank + rot + k) % tp, tp),
            (j * s + t) * STAT_SLOTS + 2 * q,
            [lo.bitcast(fx.Int32), hi.bitcast(fx.Int32)],
        )


@traced
def _owner_units(c):
    """`spreads`: this rank's own columns' AR2 / AR3 second shot
    (`AR.owner_shot`) as (token, 128-column chunk) units of a wave, dealt over
    the boundary tasks; each unit also pushes its (task, token) row-sum entry,
    so the norm tasks read every column's sum from one word."""
    s, tp, wave, bid = c["S"], c["tp"], c["wave"], c["bid"]
    units = H // tp // COLS * s
    per = -(-units // NRED)
    assert per <= WAVES, (s, tp)
    for k in range_constexpr(per):
        u = bid + NRED * k
        if (wave == k) & (u < units):
            _owner_unit(c, u)


@traced
def _owner_unit(c, u):
    """Unit u = (token u // chunks, chunk u % chunks of this rank's columns)."""
    tp, rank, lane = c["tp"], c["rank"], c["lane"]
    chunks = H // tp // COLS
    j = rank * chunks + u % chunks
    t = u // chunks
    col = j * COLS + 2 * lane
    (s0, s1), (g0, g1) = AR.owner_shot(c, ("ar2", "ar3"), t, col, u)
    s0, s1, g0, g1 = bf16_round(s0), bf16_round(s1), bf16_round(g0), bf16_round(g1)
    v = ld(c["res1"], t * H + col, fx.Float32, 2, cm=CM_DEV)
    terms = _ffn_terms(_ffn_weights(c["args"], col), s0, s1, g0, g1, v[0], v[1])
    _push_stat_entry(c, j, t, terms, u)


@traced
def stage_ffn_boundary(c, j):
    """Columns 128 j .. (module docstring): AR2 -> shared S, AR3 -> routed R;
    one hand-off of the row sums that give all three norms. With Sn = S
    shared_scale, the branch is R + r3 Sn, P = bc2 pw2, Q = rc2 RES1 and the
    residual z = r4 P (R + r3 Sn) + Q, so sum S^2, the branch's and z's sums
    of squares expand into sums known before r3 and r4 (the bf16 roundings of
    the shared term and the branch left out of the norms' sums). z ->
    `res_out`; the next input bf16(z r5 next_w) -> `out`."""
    s, tid, lane = c["S"], c["tid"], c["lane"]
    a = c["args"]
    np_ = token_passes(s)
    col = j * COLS + 2 * lane
    w = _ffn_weights(a, col)
    (ss0, ss1), (pw0, pw1), (bc0, bc1), (rc0, rc1) = w
    if const_expr(spreads(c)):
        _owner_units(c)
        # the CTA's units finish before its polls start: on one CU their
        # memory operations would queue behind the polls
        gpu.barrier()
    vals = []
    got = _reduce_passes(c, ("ar2", "ar3"), col, own_sums=spreads(c))
    for p in range_constexpr(np_):
        tt = tid // 64 + WAVES * p
        t = fx.min(tt, s - 1)
        x0, x1 = _f2(c["res1"], t * H + col)
        (s0, s1), (g0, g1) = got[p]
        s0, s1, g0, g1 = bf16_round(s0), bf16_round(s1), bf16_round(g0), bf16_round(g1)
        vals.append((s0, s1, g0, g1, x0, x1))
        if const_expr(not spreads(c)):
            sums = _ffn_terms(w, s0, s1, g0, g1, x0, x1)
            if const_expr(folds(c)):
                _stage_stats(c, t, tt < s, sums)
            else:
                _put_stats(c, c["stat2"], j, t, tt < s, sums)
    if const_expr(folds(c) and not spreads(c)):
        push_stats(c, "st2", j, 10)
    load_stats(c, c["peer"]["st2_own"] if folds(c) else c["stat2"], 10)
    nw0, nw1 = _f2(a["next_w"], col)
    for p in range_constexpr(np_):
        tt = tid // 64 + WAVES * p
        t = fx.min(tt, s - 1)
        r3 = _rsq(c, _stat(c, t, 0))
        r4 = _rsq(
            c,
            _stat(c, t, 1)
            + fx.Float32(2.0) * r3 * _stat(c, t, 2)
            + r3 * r3 * _stat(c, t, 3),
        )
        zz = (
            r4
            * r4
            * (
                _stat(c, t, 4)
                + fx.Float32(2.0) * r3 * _stat(c, t, 5)
                + r3 * r3 * _stat(c, t, 6)
            )
            + fx.Float32(2.0) * r4 * (_stat(c, t, 7) + r3 * _stat(c, t, 8))
            + _stat(c, t, 9)
        )
        r5 = _rsq(c, zz)
        s0, s1, g0, g1, x0, x1 = vals[p]
        b0 = bf16_round(g0 + bf16_round(s0 * r3 * ss0))
        b1 = bf16_round(g1 + bf16_round(s1 * r3 * ss1))
        z0 = bc0 * (b0 * r4 * pw0) + rc0 * x0
        z1 = bc1 * (b1 * r4 * pw1) + rc1 * x1
        if tt < s:
            bo.buffer_store(
                fx.Vector.from_elements([z0, z1], fx.Float32),
                rsrc(a["res_out"]),
                t * H + col,
            )
            # device scope: the attention front's tasks read it (`stages.front`)
            bo.buffer_store(
                _pair(z0 * r5 * nw0, z1 * r5 * nw1),
                rsrc(a["out"]),
                (t * H + col) // 2,
                cache_modifier=CM_DEV,
            )

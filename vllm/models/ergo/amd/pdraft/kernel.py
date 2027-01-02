# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's DSpark draft layers (5 Qwen3 layers, TP8) as persistent launches
between the layers' attention calls, one rank of the TP group, `BLOCKS` x
`THREADS` (every CTA resident), S = 8 / 16 rows (R real rows). A draft step is
6 launches around the 5 attentions:

    PRE        BND 0 (the embeddings, layer 0's input norm), QKV 0
    MID l      O, AB, GU, DN of layer l - 1, BND l, QKV l      (l = 1 .. 4)
    POST       O, AB, GU, DN of layer 4, BND 5 (the final norm) -> out

Per rank, chain CTAs C0 + c (c < 32) own column block rank * 32 + c of the
hidden state; the other C0 stream CTAs stream weights.

    O     all CTAs: o_proj (K = 1024 a rank) of the attention output; the bf16
          partial of column block b goes to its owner rank
    BND   chain CTA c (AB: after attention, BND: after the MLP): sums the 8 ranks'
          partials of its block in rank order (bf16: the all-reduce output y),
          s = bf16(y + s_prev) (the bf16 residual), all-gathers y and the
          sum-of-squares partials of s; then finishes 256 columns of every row:
          rstd from the 256 partials, x = bf16(bf16(s rstd) w), flags
    GU    stream CTA b: 64 gate + the 64 matching up rows of row group
          b % 8 + 8 (b / 8 / 7) over K part (b / 8) % 7 (32-K units), fp32
          partials to chain CTA C0 + group, which sums the 7 parts in order,
          rounds to bf16 and applies SiLU(gate) up -> h
    DN    all CTAs: down_proj (K = 2048) of h, partial to the block owner
    QKV   CTAs 16 g + k (g < 10: head g, q heads then k then v): rows of head g
          over K sixteenth k; the owner CTA of token t (t mod 16) sums the
          sixteenths and finishes the head: q / k RMSNorm (weights), neox RoPE
          -> q into q_out (bf16 [S][1024]); k / v into the layer's KV cache

The table's gate_up_proj and down_proj weights come in AITER's (16, 16)
shuffle (`shuffle_weight`): each 16-row x 32-K block is one 1 KB run in MFMA
lane order, the blocks of a 16-row block contiguous, so their loads are
lane-linear.

Hand-offs are tagged pairs (`sync.Mailbox`); peer regions are double-buffered
by the tag's parity. Tags are epoch * 64 + layer + 1 / + 2; POST's CTA 0 bumps
the epoch at the end of a step. Every wait runs under the mono's guard. The
peer regions have the S = 16 geometry at both widths, so a pair's address does
not depend on the step's width.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64

from vllm.models.ergo.amd.mono.base import BLOCKS
from vllm.models.ergo.amd.mono.common import guard, sync
from vllm.models.ergo.amd.mono.common.ops import (
    CM_DEV,
    CM_NT,
    bf16_round,
    bf_hi,
    bf_lo,
    butterfly,
    fresh,
    hw_exp2,
    hw_rsq,
    ld_i32,
    load_ptr64,
    mfma_bf16,
    rsrc,
    sfresh,
    sfresh64,
    sum_partials,
    uniform,
    wait_vmem,
    xshfl,
)
from vllm.models.ergo.amd.mono.common.plan import (
    THREADS,
    WAVES,
    kernel_sources,
    key_tuple,
)
from vllm.models.ergo.amd.mono.common.sync import Mailbox
from vllm.models.ergo.amd.mono.ops import LOG2E, ld, pack_bf16, st, traced

SOURCES = kernel_sources(__name__)

HID = 8192
W = 8
HQ, HKV, HD = 64 // W, 8 // W, 128  # q / kv heads a rank
QROWS, KROWS = HQ * HD, HKV * HD
QKV_ROWS = QROWS + 2 * KROWS  # q 1024 | k 128 | v 128
OK_K = HID // W  # o_proj K a rank
FF = 16384 // W  # MLP intermediate a rank
LAYERS = 5
SG = 16  # the rows the regions are laid out for
KCH = 128
XPAD = 8
XQ16 = HID // 16  # K sixteenth of the qkv GEMV
NH = HQ + 2 * HKV  # head groups: 10
NQT = HD // 16  # tiles a head group: 8
GUT = 8  # gate_up tiles a row group: 4 gate + the 4 matching up tiles
CPRX = BLOCKS // W  # column blocks a rank owns
C0 = BLOCKS - CPRX  # the first chain CTA
GUP = 7  # K parts of the gate_up GEMV
KSUB = 32  # gate_up K unit (one MFMA)
NSUBM = (HID // KSUB + GUP - 1) // GUP  # most units in a K part
XK = 10 * KCH  # K columns of x a gate_up CTA stages (>= NSUBM * KSUB)
XROW = XK + 8  # bf16 an x row in LDS
POLL_BATCH = 16  # mailbox specs a wait loads together
OOB = 0x3FFFFFFF  # a dword index past `BOUND`: the access is dropped
BOUND = 0x80000000
# The weight table: TAB_WORDS int64 a row. Row l (0..5): T_BND = the norm weight
# (fp32) of the boundary into layer l (row 5: the final norm). Row l (0..4):
# T_LAYER + 0 qkv_proj, 1 o_proj, 2 post-attention norm (fp32), 3 gate_up_proj
# (shuffled), 4 down_proj (shuffled), 5 q_norm (fp32), 6 k_norm (fp32). Row T_G:
# G_CS the RoPE cos / sin cache (bf16 [pos][HD]: cos HD / 2 | sin HD / 2), then
# the W ranks' peer buffers.
TAB_WORDS = 16
TAB_ROWS = LAYERS + 2
T_BND = 0
T_LAYER = 4
T_G = LAYERS + 1
G_CS = 0
G_PEER = 4
PEER_TABLE = (T_G * TAB_WORDS + G_PEER) * 8  # byte offset of the peers in the table
PRE, MID, POST = 0, 1, 2
FLAGS_OFF = 0  # the guard's peer flags: a peer buffer's first bytes

_STREAM = fx.Stream(None)


class Build(msgspec.Struct, frozen=True):
    S: int  # rows: 8 or 16
    R: int  # real rows (<= S)
    kind: int  # PRE, MID or POST
    eps: float


def _lay(items, start=0):
    """(name -> (byte offset, bytes), total bytes); regions 256 B aligned."""
    out, off = {}, start
    for name, n in items:
        off = (off + 255) // 256 * 256
        out[name] = (off, n)
        off += n
    return out, (off + 4095) // 4096 * 4096


def scratch_layout():
    return _lay(
        [
            ("stream", SG * HID * 4),
            ("smid", SG * HID * 4),
            ("xin", SG * HID * 2),
            ("xf", BLOCKS * 8),
            ("xn", SG * HID * 2),
            ("xnf", BLOCKS * 8),
            ("qx", NH * 16 * NQT * 16 * SG * 8),
            ("gx", CPRX * GUP * GUT * SG * 16 * 8),
            ("h", SG * FF * 2),
            ("hf", CPRX * 8),
        ]
    )


def peer_layout():
    return _lay(
        [
            ("op", 2 * W * SG * (HID // 2) * 8),
            ("dp", 2 * W * SG * (HID // 2) * 8),
            ("orr", 2 * SG * (HID // 2) * 8),
            ("yrr", 2 * SG * (HID // 2) * 8),
            ("ssa4p", 2 * 4 * SG * BLOCKS * 8),
            ("ssg4p", 2 * 4 * SG * BLOCKS * 8),
        ],
        start=guard.FLAG_BYTES,
    )


def sel_peer(pl, d):
    p = pl[0]
    for r_ in range_constexpr(1, W):
        p = (d == r_).select(pl[r_], p)
    return p


def bf_tile_load_mma(wbase, row16, ldk, k, lane, ok=None, nbytes=None):
    """16 rows x 128 K in the MFMA A layout (zeros when not `ok`)."""
    rowm = row16 + lane % 16
    kk = k + 8 * (lane // 16)
    return [
        ld(
            wbase,
            (rowm * ldk + kk + 32 * qq) // 2,
            n=4,
            cm=CM_NT,
            nbytes=nbytes,
            mask=ok,
        )
        for qq in range(4)
    ]


_BUILDS: dict = {}


def build(key: Build):
    if key in _BUILDS:
        return _BUILDS[key]
    keyed = key_tuple(key, SOURCES)
    S, R, KIND, EPS = key.S, key.R, key.kind, key.eps
    assert S in (8, 16) and 1 <= R <= S, (S, R)
    lay, _ = scratch_layout()
    play, _ = peer_layout()
    YROW = OK_K + XPAD
    CO = OK_K // KCH // WAVES
    CD = FF // KCH // WAVES
    NPF = S * 8 * 16 // THREADS  # finisher items a thread
    name = f"ergo_pdraft_s{S}_r{R}_k{KIND}"

    @fx.struct
    class Misc:
        rs: fx.Array[fx.Float32, 6 * S + 32, 16]

    @fx.struct
    class StageO:
        y: fx.Array[fx.Int32, S * YROW // 2, 16]
        red: fx.Array[fx.Float32, WAVES * 2 * 64 * 4, 16]

    @fx.struct
    class StageQ:
        red: fx.Array[fx.Float32, WAVES * 4 * 64 * 4, 16]
        own: fx.Array[fx.Float32, NQT * 16, 16]

    @fx.struct
    class StageD:
        red: fx.Array[fx.Float32, WAVES * 2 * 64 * 4, 16]

    @fx.struct
    class StageX:
        x: fx.Array[fx.Int32, S * XROW // 2, 16]

    @fx.union
    class StageLds:
        o_: StageO
        q_: StageQ
        d_: StageD
        x_: StageX

    def reg(base, region):
        return base + fx.Int64(lay[region][0])

    def sreg(base, region):
        return sync.sreg(base, lay[region][0], region)

    def preg(base, region):
        return sync.preg(base, play[region][0], region)

    def poll(tag, specs, live=None):
        return Mailbox(tag).poll(specs, POLL_BATCH, live)

    def p64(words, i):
        lo = uniform(words[2 * i])
        hi = uniform(words[2 * i + 1])
        return (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))

    def tab_ptrs(wtab, row, first, n):
        words = []
        for i in range_constexpr(n // 2):
            v = ld(wtab, row * (2 * TAB_WORDS) + 2 * first + 4 * i, n=4)
            words += [v[e] for e in range(4)]
        return [p64(words, j) for j in range(n)]

    # ------------------------------------------------------------ the token norm
    @traced
    def tok_rstd(tag, tid, lane, rs_out, red, pbase):
        """Rstd of every token from the 256 owners' sum-of-squares partials at
        pbase ((t * BLOCKS + CTA) * 4): waves 4 g .. 4 g + 3 sum tokens g (mod 2)
        in CTA order, r = rsqrt(P / HID + eps) -> rs_out[t]."""
        tid = fresh(tid)
        w = tid // 64
        tg = w // 4
        specs = [
            (pbase, ((2 * i + tg) * BLOCKS + tid % BLOCKS) * 4, 1)
            for i in range(S // 2)
        ]
        got = poll(tag, specs)
        for i in range_constexpr(S // 2):
            va = butterfly(got[i][0].bitcast(fx.Float32), (32, 16, 8, 4, 2, 1))
            if lane == 0:
                fx.ptr_store(va, red + ((2 * i + tg) * 4 + w % 4))
        gpu.barrier()
        if tid < S:
            p = fx.Float32(0.0)
            for w_ in range_constexpr(4):
                p = p + fx.ptr_load(red + (tid * 4 + w_))
            fx.ptr_store(
                hw_rsq(p * fx.Float32(1.0 / HID) + fx.Float32(EPS)), rs_out + tid
            )
        gpu.barrier()

    # ------------------------------------------------------------ BND / AB
    @traced
    def boundary(
        peer,
        pl,
        scratch,
        src,
        rr,
        p4,
        flag,
        st_in,
        st_out,
        x_out,
        w_next,
        tag,
        tid,
        bid,
        lane,
        rank,
        rsl,
        emb=None,
        final=False,
    ):
        """Chain CTA C0 + c: owner of block ob = rank * 32 + c, then finisher of
        the 256 columns 256 c .. of every row: s -> st_out, x -> x_out, 8 flags.
        `emb`: the embeddings are the residual and there is no partial (PRE)."""
        tid = fresh(tid)
        par = tag & 1
        c = bid - C0
        pp = tid % 16
        tt = fx.min(tid // 16, S - 1)
        live = tid < 16 * S
        ob = rank * CPRX + c
        col = ob * 32 + 2 * pp
        always = fx.Int32(0) == fx.Int32(0)

        def st_at(ok, t, cl):
            if const_expr(emb is not None):
                xw = ld(emb, (t * HID + cl) // 2, nbytes=R * HID * 2, mask=ok & (t < R))
                return bf_lo(xw), bf_hi(xw)
            v = ld(st_in, t * HID + cl, n=2, cm=CM_DEV)
            return v[0].bitcast(fx.Float32), v[1].bitcast(fx.Float32)

        # BND: block ob's residual was written by another chain CTA's AB
        # finisher; it is final here because DN's wait (hf) transitively covers
        # every xf block
        a0, a1 = st_at(live, tt, col)
        # finisher item e = tid + THREADS i: token e / 128, block
        # 8 c + (e % 128) / 16, pair e % 16; its residual and norm weight load
        # ahead of the polls
        tts, cols, fspecs, pre = [], [], [], []
        for i in range_constexpr(NPF):
            e = tid + THREADS * i
            t_ = e // 128
            blk = 8 * c + (e % 128) // 16
            p_ = e % 16
            tts.append(t_)
            cols.append(blk * 32 + 2 * p_)
            fspecs.append(
                (preg(peer, rr), (par * SG + t_) * (HID // 2) + blk * 16 + p_, 1)
            )
            pre.append((st_at(always, t_, cols[-1]), ld(w_next, cols[-1], n=2)))
        if live:
            if const_expr(emb is not None):
                wr = fx.Int32(0)
            else:
                y0, y1 = sum_partials(
                    lambda specs: poll(tag, specs),
                    preg(peer, src),
                    lambda s_: ((par * W + s_) * SG + tt) * (HID // 2) + ob * 16 + pp,
                    W,
                )
                wr = pack_bf16(y0, y1)
            q0 = bf16_round(bf_lo(wr) + a0)
            q1_ = bf16_round(bf_hi(wr) + a1)
            q1 = butterfly(q0 * q0 + q1_ * q1_, (1, 2, 4, 8))
            if pp == 0:
                i0 = ((par * SG + tt) * BLOCKS + ob) * 4
                for pb in pl:
                    Mailbox(tag).put(preg(pb, p4), i0, q1)
            for pb in pl:
                i1 = (par * SG + tt) * (HID // 2) + ob * 16 + pp
                Mailbox(tag).put(preg(pb, rr), i1, wr)
        got = poll(tag, fspecs)
        pbase = sync.shift(preg(peer, p4), fx.Int64(par * SG * BLOCKS * 4 * 8))
        tok_rstd(tag, tid, lane, rsl, rsl + 2 * S, pbase)
        for i in range_constexpr(NPF):
            t_ = tts[i]
            cl = cols[i]
            (b0, b1), wn = pre[i]
            s0 = bf16_round(bf_lo(got[i][0]) + b0)
            s1 = bf16_round(bf_hi(got[i][0]) + b1)
            bo.buffer_store(
                fx.Vector.from_elements(
                    [s0.bitcast(fx.Int32), s1.bitcast(fx.Int32)], fx.Int32
                ),
                rsrc(st_out),
                t_ * HID + cl,
                cache_modifier=CM_DEV,
            )
            r = fx.ptr_load(rsl + t_)
            xw = pack_bf16(
                bf16_round(s0 * r) * wn[0].bitcast(fx.Float32),
                bf16_round(s1 * r) * wn[1].bitcast(fx.Float32),
            )
            if const_expr(final):
                i2 = (t_ < R).select(fx.Int32((t_ * HID + cl) // 2), fx.Int32(OOB))
                st(x_out, i2, xw, nbytes=BOUND)
            else:
                bo.buffer_store(
                    xw, rsrc(x_out), (t_ * HID + cl) // 2, cache_modifier=CM_DEV
                )
        rocdl.s_waitcnt(vmcnt=0, expcnt=0, lgkmcnt=0)
        gpu.barrier()
        if const_expr(not final):  # noqa: SIM102
            if tid < 8:
                Mailbox(tag).put(sreg(scratch, flag), 8 * c + tid, fx.Int32(1))

    # ------------------------------------------------------------ QKV
    # Group gq = bid / 16 < NH holds head gq's 8 tiles (q heads, then k, then
    # v); CTA k16 = bid % 16 of the group takes K sixteenth k16 (512); wave w
    # takes K chunk w % 4 (128) of tiles 4 (w / 4) .. + 4. After the partial
    # sums, CTA k16 owns the tokens t = k16 (mod 16).
    def q8_loads(w_qkv, bid, lane, wave):
        k16 = bid % 16
        gq = bid // 16
        ok = gq < NH
        th = wave // 4
        return [
            bf_tile_load_mma(
                w_qkv,
                fx.min(gq, NH - 1) * HD + 16 * (4 * th + j),
                HID,
                k16 * XQ16 + (wave % 4) * KCH,
                lane,
                ok,
                QKV_ROWS * HID * 2,
            )
            for j in range(4)
        ]

    @traced
    def finish_loads(hh, tt, p, cs, pos, wq, wk, slots):
        """The loads of finish() that do not depend on the exchange: norm
        weight, RoPE cos / sin, KV slot."""
        isq = hh < HQ
        wv = ld(isq.select(wq, wk), 2 * p, n=2)
        tr = fx.min(tt, R - 1)
        ps = ld_i32(pos, tr * 2)  # int64 positions: the low word
        i = (2 * p) % (HD // 2)  # the frequency index of element 2p
        cw = ld_i32(cs, (ps * HD + i) // 2)
        sw = ld_i32(cs, (ps * HD + HD // 2 + i) // 2)
        return wv, (bf_lo(cw), bf_hi(cw), bf_lo(sw), bf_hi(sw)), ld_i32(slots, tr * 2)

    @traced
    def finish(w2, hh, tt, p, q_out, cs, pos, wq, wk, kv_cache, slots):
        """Head hh (uniform), token tt (uniform in the wave), lane p = elements
        (2p, 2p + 1): q / k RMSNorm (weights) and neox RoPE; v as is. q ->
        q_out; k / v of a real row -> the KV cache
        ([block][1][block size][k HD | v HD] bf16) at the row's slot."""
        x0 = bf_lo(w2)
        x1 = bf_hi(w2)
        isv = hh >= HQ + HKV
        ss = butterfly(x0 * x0 + x1 * x1, (1, 2, 4, 8, 16, 32))
        rs = hw_rsq(ss * fx.Float32(1.0 / HD) + fx.Float32(EPS))
        wv, (c0, c1, s0, s1), pslot = finish_loads(hh, tt, p, cs, pos, wq, wk, slots)
        n0 = bf16_round(bf16_round(x0 * rs) * wv[0].bitcast(fx.Float32))
        n1 = bf16_round(bf16_round(x1 * rs) * wv[1].bitcast(fx.Float32))
        m0 = xshfl(n0, 32)
        m1 = xshfl(n1, 32)
        sg = (p < 32).select(fx.Float32(-1.0), fx.Float32(1.0))
        o0 = isv.select(x0, n0 * c0 + sg * m0 * s0)
        o1 = isv.select(x1, n1 * c1 + sg * m1 * s1)
        if hh < HQ:
            bo.buffer_store(
                pack_bf16(o0, o1),
                rsrc(q_out),
                (tt * QROWS + hh * HD) // 2 + p,
                cache_modifier=CM_DEV,
            )
        if hh >= HQ:
            slot = (tt < R).select(uniform(pslot), fx.Int32(-1))
            if slot >= 0:
                base = (
                    kv_cache
                    + fx.Int64(slot) * fx.Int64(2 * HD * 2)
                    + isv.select(fx.Int64(HD * 2), fx.Int64(0))
                )
                bo.buffer_store(pack_bf16(o0, o1), rsrc(base), p, cache_modifier=CM_DEV)

    @traced
    def stage_qkv(
        q_ops,
        scratch,
        q_out,
        cs,
        pos,
        wq,
        wk,
        kv_cache,
        slots,
        tag,
        tid,
        bid,
        lane,
        wave,
        red,
        own,
    ):
        tid = fresh(tid)
        lane = fresh(lane)
        g = lane // 16
        k16 = bid % 16
        gq = bid // 16
        if gq < NH:
            if tid < 16:  # the boundary into the layer (tag - 1): K columns 512 k16 ..
                poll(tag - 1, [(sreg(scratch, "xnf"), k16 * 16 + tid, 1)])
            gpu.barrier()
            t = lane % 16
            xb = []
            for qq in range_constexpr(4):
                kk = (wave % 4) * KCH + 8 * g + 32 * qq
                xb.append(
                    ld(
                        reg(scratch, "xn"),
                        (t * HID + k16 * XQ16 + kk) // 2,
                        n=4,
                        cm=CM_DEV,
                        nbytes=S * HID * 2,
                        mask=t < S,
                    )
                )
            rocdl.sched_barrier(0)
            for j in range_constexpr(4):
                acc = fx.Vector.filled(4, 0.0, fx.Float32)
                for qq in range_constexpr(4):
                    acc = mfma_bf16(
                        q_ops[j][qq].bitcast(fx.BFloat16),
                        xb[qq].bitcast(fx.BFloat16),
                        acc,
                    )
                fx.ptr_store(acc, red + ((wave * 4 + j) * 64 + lane) * 4)
            gpu.barrier()
            for it_ in range_constexpr((NQT * 8 * S + THREADS - 1) // THREADS):
                e = tid + THREADS * it_
                if e < NQT * 8 * S:
                    n = e // (8 * S)
                    rp = (e // S) % 8
                    tt = e % S
                    v = []
                    for h2 in range_constexpr(2):
                        rr = 2 * rp + h2
                        s_ = fx.Float32(0.0)
                        for kc in range_constexpr(4):
                            w = (n // 4) * 4 + kc
                            s_ = s_ + fx.ptr_load(
                                red
                                + (
                                    ((w * 4 + n % 4) * 64 + 16 * (rr // 4) + tt) * 4
                                    + rr % 4
                                )
                            )
                        v.append(s_)
                    if (tt % 16) == k16:
                        for h2 in range_constexpr(2):
                            fx.ptr_store(v[h2], own + (n * 16 + 2 * rp + h2))
                    else:
                        for h2 in range_constexpr(2):
                            Mailbox(tag).put(
                                sreg(scratch, "qx"),
                                (((gq * 16 + k16) * NQT + n) * 16 + 2 * rp + h2) * S
                                + tt,
                                v[h2],
                            )
            gpu.barrier()
            # owner wave 0: token tt = k16; lane p = (tile n = p / 8, row pair p % 8)
            if (tid < 64) & (k16 < S):
                p = lane
                n = p // 8
                rp = p % 8
                tt = k16
                specs, live = [], []
                for src in range_constexpr(16):
                    for h2 in range_constexpr(2):
                        specs.append(
                            (
                                sreg(scratch, "qx"),
                                (((gq * 16 + src) * NQT + n) * 16 + 2 * rp + h2) * S
                                + tt,
                                1,
                            )
                        )
                        live.append(fx.Int32(src) != k16)
                got = poll(tag, specs, live)
                tot = []
                for h2 in range_constexpr(2):
                    s_ = fx.Float32(0.0)
                    mine = fx.ptr_load(own + (n * 16 + 2 * rp + h2))
                    for src in range_constexpr(16):
                        s_ = s_ + (fx.Int32(src) == k16).select(
                            mine, got[2 * src + h2][0].bitcast(fx.Float32)
                        )
                    tot.append(s_)
                w2 = pack_bf16(tot[0], tot[1])
                finish(w2, gq, tt, p, q_out, cs, pos, wq, wk, kv_cache, slots)

    # ------------------------------------------------------------ O: o_proj, push
    def o_loads(w_o, bid, lane, wave):
        ops = []
        for i in range_constexpr(2):
            for ci in range_constexpr(CO):
                c = wave + WAVES * ci
                ops.append(
                    bf_tile_load_mma(w_o, bid * 32 + 16 * i, OK_K, c * KCH, lane)
                )
        return ops

    @traced
    def stage_o(o_ops, ain, pl, tag, tid, bid, lane, wave, rank, yl, red):
        """o_proj on the attention output (bf16 [R][1024], written between the
        launches); padding rows take row R - 1."""
        tid = fresh(tid)
        lane = fresh(lane)
        par = tag & 1
        g = lane // 16
        npc = S * OK_K // 8
        xs = []
        for i in range_constexpr((npc + THREADS - 1) // THREADS):
            e = tid + THREADS * i
            ts = fx.min(e // (OK_K // 8), S - 1)
            t = fx.min(ts, R - 1)
            kk = (e % (OK_K // 8)) * 8
            xs.append((e, ts, kk, ld(ain, (t * OK_K + kk) // 2, n=4)))
        for e, ts, kk, xv in xs:
            if e < npc:
                fx.ptr_store(xv, yl + (ts * YROW + kk) // 2)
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
                    accs[i] = mfma_bf16(
                        o_ops[i * CO + ci][qq].bitcast(fx.BFloat16), b, accs[i]
                    )
        for i in range_constexpr(2):
            fx.ptr_store(accs[i], red + ((wave * 2 + i) * 64 + lane) * 4)
        gpu.barrier()
        push_rows(pl, "op", tag, par, tid, bid, rank, red)

    @traced
    def push_rows(pl, region, tag, par, tid, bid, rank, red):
        if tid < 16 * S:
            pp = tid % 16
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
            Mailbox(tag).put(
                preg(sel_peer(pl, bid // CPRX), region),
                ((par * W + rank) * SG + tt) * (HID // 2) + bid * 16 + pp,
                pack_bf16(v[0], v[1]),
            )

    def dn_loads(w_dn, bid, lane, wave):
        """16 x 128 tiles of the shuffled down_proj: 4 1 KB blocks each."""
        ops = []
        for i in range_constexpr(2):
            for ci in range_constexpr(CD):
                kb = (bid * 2 + i) * (FF // 32) + (wave + WAVES * ci) * (KCH // 32)
                ops.append(
                    [
                        ld(w_dn, ((kb + qq) * 512 + 8 * lane) // 2, n=4, cm=CM_NT)
                        for qq in range(4)
                    ]
                )
        return ops

    # ------------------------------------------------------------ GU
    def gu_ids(bid):
        """Stream CTA bid's (row group, K part, first 32-K unit, units)."""
        j = bid // 8
        grp = bid % 8 + 8 * (j // GUP)
        kp = j % GUP
        k0 = (HID // KSUB) * kp // GUP
        k1 = (HID // KSUB) * (kp + 1) // GUP
        return grp, kp, k0, k1 - k0

    def gu_loads(w_gu, bid, lane, wave):
        """Wave w: tile w (gate tiles 0..3, up tiles 4..7) over the K part, one
        1 KB block of the shuffled gate_up a 32-K unit."""
        grp, _, k0, n = gu_ids(bid)
        row = grp * 64 + (wave < 4).select(16 * wave, FF + 16 * (wave - 4))
        e0 = ((row // 16) * (HID // KSUB) + k0) * 512 + 8 * lane
        nbytes = 2 * FF * HID * 2
        return [
            ld(w_gu, (e0 + j * 512) // 2, n=4, cm=CM_NT, nbytes=nbytes, mask=j < n)
            for j in range(NSUBM)
        ]

    @traced
    def stage_gu(u_ops, w_dn, scratch, tag, tid, bid, lane, wave, xl):
        """Stream CTA: the gate_up partials of its tile over its K part -> chain
        CTA C0 + group; returns the down_proj weights, issued after them."""
        tid = fresh(tid)
        lane = fresh(lane)
        g = lane // 16
        grp, kp, k0s, nsub = gu_ids(bid)
        kc0 = k0s * KSUB  # first K column
        kcn = nsub * KSUB  # K columns
        b0_ = kc0 // 32  # first x block
        nb_ = (kc0 + kcn + 31) // 32 - b0_
        if tid < XK // 32 + 1:
            poll(tag, [(sreg(scratch, "xf"), b0_ + tid, 1)], [tid < nb_])
        gpu.barrier()
        NV = S * XK // 8
        xs = []  # every x load before any LDS store: one round trip
        for it in range_constexpr((NV + THREADS - 1) // THREADS):
            e = tid + THREADS * it
            tt = e // (XK // 8)
            cc = (e % (XK // 8)) * 8
            v = ld(
                reg(scratch, "xin"),
                (tt * HID + kc0 + cc) // 2,
                n=4,
                cm=CM_DEV,
                nbytes=S * HID * 2,
                mask=(e < NV) & (cc < kcn),
            )
            xs.append((e, tt, cc, v))
        for e, tt, cc, v in xs:
            if e < NV:
                fx.ptr_store(v, xl + (tt * XROW + cc) // 2)
        gpu.barrier()
        t = fx.min(lane % 16, S - 1)
        a2 = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
        for j in range_constexpr(NSUBM):
            b = fx.Vector(
                fx.ptr_load(
                    xl + (t * XROW + j * KSUB + 8 * g) // 2,
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
            ).bitcast(fx.BFloat16)
            a2[j % 2] = mfma_bf16(u_ops[j].bitcast(fx.BFloat16), b, a2[j % 2])
        acc = a2[0] + a2[1]
        tt = lane % 16
        if tt < S:
            P = (((grp * GUP + kp) * GUT + wave) * S + tt) * 16 + 4 * g
            for h in range_constexpr(2):
                Mailbox(tag).put_words(
                    sreg(scratch, "gx"),
                    P + 2 * h,
                    [acc[2 * h].bitcast(fx.Int32), acc[2 * h + 1].bitcast(fx.Int32)],
                )
        # acknowledge the puts before the down_proj loads, which would delay
        # their visibility
        wait_vmem()
        return dn_loads(w_dn, sfresh(bid), lane, wave)

    @traced
    def gu_reduce(scratch, tag, tid, c):
        """Chain CTA C0 + c: h columns 64 c .. = SwiGLU of the 7 K parts'
        partials (summed in part order, rounded to bf16), then flag hf[c]."""
        tid = fresh(tid)
        if tid < 32 * S:
            tt = tid // 32
            col = 2 * (tid % 32)
            n = col // 16
            r = col % 16
            specs = [
                (
                    sreg(scratch, "gx"),
                    (((c * GUP + kp) * GUT + n + 4 * half) * S + tt) * 16 + r,
                    2,
                )
                for kp in range(GUP)
                for half in range(2)
            ]
            got = poll(tag, specs)
            tot = []
            for half in range_constexpr(2):
                for h2 in range_constexpr(2):
                    s_ = fx.Float32(0.0)
                    for kp in range_constexpr(GUP):
                        s_ = s_ + got[2 * kp + half][h2].bitcast(fx.Float32)
                    tot.append(bf16_round(s_))  # the bf16 gate_up output
            hv = []
            for h2 in range_constexpr(2):
                gt = tot[h2]
                silu = gt / (fx.Float32(1.0) + hw_exp2(gt * fx.Float32(-LOG2E)))
                hv.append(silu * tot[2 + h2])
            bo.buffer_store(
                pack_bf16(hv[0], hv[1]),
                rsrc(reg(scratch, "h")),
                (tt * FF + c * 64 + col) // 2,
                cache_modifier=CM_DEV,
            )
        rocdl.s_waitcnt(vmcnt=0, expcnt=0, lgkmcnt=0)
        gpu.barrier()
        if tid == 0:
            Mailbox(tag).put(sreg(scratch, "hf"), c, fx.Int32(1))

    # ------------------------------------------------------------ DN: down_proj, push
    @traced
    def stage_dn(d_ops, scratch, pl, tag, tid, bid, lane, wave, rank, red):
        lane = fresh(lane)
        tid = fresh(tid)
        if tid < CPRX:
            poll(tag, [(sreg(scratch, "hf"), tid, 1)])
        gpu.barrier()
        tid = fresh(tid)
        par = tag & 1
        g = lane // 16
        t = lane % 16
        hb = []
        for ci in range_constexpr(CD):
            c = wave + WAVES * ci
            for qq in range_constexpr(4):
                k = t * FF + c * KCH + 8 * g + 32 * qq
                hb.append(
                    ld(
                        reg(scratch, "h"),
                        k // 2,
                        n=4,
                        cm=CM_DEV,
                        nbytes=S * FF * 2,
                        mask=t < S,
                    )
                )
        rocdl.sched_barrier(0)
        accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
        for i in range_constexpr(2):
            for ci in range_constexpr(CD):
                for qq in range_constexpr(4):
                    accs[i] = mfma_bf16(
                        d_ops[i * CD + ci][qq].bitcast(fx.BFloat16),
                        hb[ci * 4 + qq].bitcast(fx.BFloat16),
                        accs[i],
                    )
        for i in range_constexpr(2):
            fx.ptr_store(accs[i], red + ((wave * 2 + i) * 64 + lane) * 4)
        gpu.barrier()
        push_rows(pl, "dp", tag, par, tid, bid, rank, red)

    # ------------------------------------------------------------ a launch's halves
    def ids(A):
        tid = fresh(A["tid"])
        return tid, tid % 64, tid // 64, sfresh(A["bid"])

    def peers(A):
        pl = tab_ptrs(A["wtab"], T_G, G_PEER, W)
        return pl, sel_peer(pl, A["rank"])

    @traced
    def into_layer(layer, A, first=False):
        """The boundary into `layer` (the MLP boundary of layer - 1, or the
        embeddings), then layer's QKV -> q_out and the KV cache."""
        wtab, rank, rsl = A["wtab"], A["rank"], A["rsl"]
        scratch = sfresh64(A["scratch"])
        tb = A["base"] + layer + 1
        tid, lane, wave, bid = ids(A)
        lw = tab_ptrs(wtab, layer, T_LAYER, 8)
        qo = q8_loads(lw[0], bid, lane, wave)
        bw = tab_ptrs(wtab, layer, T_BND, 2)
        pl, peer = peers(A)
        if bid >= C0:
            boundary(
                peer,
                pl,
                scratch,
                "dp",
                "yrr",
                "ssg4p",
                "xnf",
                reg(scratch, "smid"),
                reg(scratch, "stream"),
                reg(scratch, "xn"),
                bw[0],
                tb,
                tid,
                bid,
                lane,
                rank,
                rsl,
                emb=A["x_in"] if first else None,
            )
        tid, lane, wave, bid = ids(A)
        stage_qkv(
            qo,
            scratch,
            A["q_out"],
            tab_ptrs(wtab, T_G, G_CS, 2)[0],
            A["pos"],
            lw[5],
            lw[6],
            A["kv_cache"],
            A["slots"],
            tb + 1,
            tid,
            bid,
            lane,
            wave,
            A["sq"].red.ptr,
            A["sq"].own.ptr,
        )

    @traced
    def out_of_layer(layer, A):
        """Layer `layer` after its attention: O, AB, GU, DN (partials pushed)."""
        wtab, rank, rsl = A["wtab"], A["rank"], A["rsl"]
        scratch = sfresh64(A["scratch"])
        tl = A["base"] + layer + 2
        tid, lane, wave, bid = ids(A)
        lw = tab_ptrs(wtab, layer, T_LAYER, 6)
        pl, peer = peers(A)
        o_ops = o_loads(lw[1], bid, lane, wave)
        so, red_d = A["so"], A["sd"].red.ptr
        stage_o(
            o_ops, A["ain"], pl, tl, tid, bid, lane, wave, rank, so.y.ptr, so.red.ptr
        )
        tid, lane, wave, bid = ids(A)
        if bid >= C0:
            boundary(
                peer,
                pl,
                scratch,
                "op",
                "orr",
                "ssa4p",
                "xf",
                reg(scratch, "stream"),
                reg(scratch, "smid"),
                reg(scratch, "xin"),
                lw[2],
                tl,
                tid,
                bid,
                lane,
                rank,
                rsl,
            )
            tid, lane, wave, bid = ids(A)
            d_ops = dn_loads(lw[4], bid, lane, wave)
            gu_reduce(scratch, tl, tid, bid - C0)
            tid, lane, wave, bid = ids(A)
            stage_dn(d_ops, scratch, pl, tl, tid, bid, lane, wave, rank, red_d)
        else:
            u_ops = gu_loads(lw[3], bid, lane, wave)
            d_ops = stage_gu(
                u_ops, lw[4], scratch, tl, tid, bid, lane, wave, A["sx"].x.ptr
            )
            tid, lane, wave, bid = ids(A)
            stage_dn(d_ops, scratch, pl, tl, tid, bid, lane, wave, rank, red_d)

    # ------------------------------------------------------------ kernel
    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def pdraft(
        x_in: Int64,
        out: Int64,
        ain: Int64,
        q_out: Int64,
        wtab: Int64,
        pos: Int64,
        scratch: Int64,
        epoch: Int64,
        rank: Int32,
        layer: Int32,
        kv_cache: Int64,
        slots: Int64,
    ):
        _ = keyed
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        alloc = fx.SharedAllocator()
        ml = alloc.allocate(Misc).peek()
        sl = alloc.allocate(StageLds)
        ep = uniform(ld_i32(epoch, 0, CM_DEV))
        base = (ep & 0x1FFFFFF) * 64
        peer_tab = wtab + fx.Int64(PEER_TABLE)
        with guard.scope(
            guard.Guard(
                epoch,
                own=load_ptr64(peer_tab, rank),
                peers=peer_tab,
                rank=rank,
                npes=W,
                flags_offset=FLAGS_OFF,
            )
        ):
            A = {
                "tid": tid,
                "bid": bid,
                "scratch": scratch,
                "rank": rank,
                "base": base,
                "wtab": wtab,
                "pos": pos,
                "ain": ain,
                "q_out": q_out,
                "rsl": ml.rs.ptr,
                "so": sl.o_.peek(),
                "sq": sl.q_.peek(),
                "sd": sl.d_.peek(),
                "sx": sl.x_.peek(),
                "x_in": x_in,
                "kv_cache": kv_cache,
                "slots": slots,
            }
            if const_expr(KIND == PRE):
                into_layer(fx.Int32(0), A, first=True)
            elif const_expr(KIND == MID):
                out_of_layer(layer - 1, A)
                into_layer(layer, A)
            else:
                out_of_layer(fx.Int32(LAYERS - 1), A)
                tid2, lane2, _, bid2 = ids(A)
                bw = tab_ptrs(wtab, fx.Int32(LAYERS), T_BND, 2)
                pl, peer = peers(A)
                if bid2 >= C0:
                    boundary(
                        peer,
                        pl,
                        scratch,
                        "dp",
                        "yrr",
                        "ssg4p",
                        "xnf",
                        scratch + fx.Int64(lay["smid"][0]),
                        scratch + fx.Int64(lay["stream"][0]),
                        out,
                        bw[0],
                        base + LAYERS + 1,
                        tid2,
                        bid2,
                        lane2,
                        rank,
                        ml.rs.ptr,
                        final=True,
                    )
                # every CTA read the epoch before DN's wait: the hf flags need
                # every chain CTA's reduce, which needs every stream CTA's partials
                if (bid == 0) & (tid == 0):
                    bo.buffer_store(ep + 1, rsrc(epoch), 0, cache_modifier=CM_DEV)

    @flyc.jit
    def launch(
        x_in: Int64,
        out: Int64,
        ain: Int64,
        q_out: Int64,
        wtab: Int64,
        pos: Int64,
        scratch: Int64,
        epoch: Int64,
        rank: Int32,
        layer: Int32,
        kv_cache: Int64,
        slots: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        pdraft(
            x_in,
            out,
            ain,
            q_out,
            wtab,
            pos,
            scratch,
            epoch,
            rank,
            layer,
            kv_cache,
            slots,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    _BUILDS[key] = launch
    return launch

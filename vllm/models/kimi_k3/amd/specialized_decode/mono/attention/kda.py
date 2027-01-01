# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K1 ``kda_pre``: one Kimi-K3 KDA layer from the AttnRes seam to the gated core
output, for a spec-verify step (R requests x L tokens, S = R L rows).

One launch a layer, ``BLOCKS`` CTAs x ``THREADS`` threads, in three roles so that
no CTA that polls a mailbox has weight loads in flight (a poll's load retires
behind every earlier load):

    attn CTAs 0 .. 55   slice (128 hidden columns each): prefix (+ delta) ->
                        bf16 prefix out, per-source partial sum of squares and
                        qk dot (PART); gate (token t on CTA t): softmax weights
                        (WGT); mix: the softmax mix, its partial sum of squares
                        (MSQ), every slice's -> output RMSNorm -> bf16 x rows
                        (plain device-scope stores, an XRDY flag a slice)
    gemv CTAs 56 ..     in_proj, two 16-row groups each: the first group's
                        weights issued at kernel start, the second's as x lands
                        -> q|k|v|g|f_a|beta (PROJ)
    kda tasks           (R x 12 heads x 8 v-chunks) on CTAs 0 ..: inputs that
                        need no hand-off loaded first (metadata, conv window,
                        state rows, f_b rows), then conv update of the owned
                        channels (q / k out through QK), f_b MFMA + lower-bound
                        gate, l2norm, the recurrence on 16 state rows (a state a
                        token written), partial norms (ONRM), gated RMSNorm ->
                        core_out

``ring`` (ReplaySSM, ``ops/kda_replayssm.py``): a request has one state slot, read
and not written; the conv threads record each token's raw v, a head's first
task its normalized k, decay and beta in the ring, which the commit after
sampling folds into the state.

Rounding follows the original path where it is elementwise (the AttnRes prefix
add, every bf16 hand-off between the original kernels); split-K reductions
differ only in their order.
"""

import math
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from vllm.models.kimi_k3.amd.specialized_decode.mono.common.debug import (
    region_ids,
    stamp,
    stamp_begin,
    stamp_flush,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    CM_DEV,
    CM_NT,
    bf_hi,
    bf_lo,
    butterfly,
    hw_exp2,
    hw_rcp,
    hw_rsq,
    lane_gather,
    ld_i32,
    mfma_bf16,
    ordered_sum,
    readlane,
    row_sum,
    rsrc,
    traced,
    uniform,
    wave_max,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    KernelAbi,
    first_task,
    key_tuple,
    pair_layout,
    source_digest,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.sync import (
    Mailbox,
    publish,
    sreg,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.stages.gemv import token_tiles
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

HIDDEN = 7168
NA = 56  # attn CTAs
COLS = HIDDEN // NA  # 128 columns a slice
QC = COLS // 4  # threads a (token, source) row: 4 columns each
GSL = 7  # slices a gate / mix-norm thread sums (NA = 8 x 7)
HD = 128
NH = 12  # local heads at TP8
PROJ = NH * HD  # 1536
QKV = 3 * PROJ
G2_0 = QKV
FA_0 = G2_0 + PROJ  # 6144
BETA_0 = FA_0 + HD  # 6272
NPROJ = 6288  # in_proj rows a rank holds (6284 + 4 pad)
ROWS = 16
GEMV_TASKS = NPROJ // ROWS  # 393
GEMV_CTAS = (GEMV_TASKS + 1) // 2  # 197
KCH = 128  # K a chunk: 4 MFMAs of 32
NKCH = HIDDEN // KCH  # 56
PER_WAVE = NKCH // WAVES  # 7
VCH = 16  # state rows a KDA task
NVCH = HD // VCH  # 8
CONV_W = 4
LOG2E = 1.0 / math.log(2.0)
LDS_PAD = 8  # bf16 a padded x row
MAX_S = 64  # rows a launch
XT = 8  # x rows a gemv tile past 8 rows (16 padded 7168-wide rows exceed LDS)
# every source's slice in LDS up to this; past it the prefix only
VALS_BYTES = 96 * 1024
MSQ0 = 1024  # red: the mix's sums of squares (the weights below)
# timeline points: start, slice, gate, mix, load_x, gemv0, gemv1, k.stage,
# k.conv, k.gates, k.recur, k.norm
TL_POINTS = 15

assert NA + GEMV_CTAS <= BLOCKS and NA == 8 * GSL

_STREAM = fx.Stream(None)
REGIONS = ("part", "wgt", "msq", "xrdy", "proj", "qk", "onrm")
TOK_REGIONS = ("pfx",)  # the token-major AttnRes's (``KdaPreBuild.ar_tok``)
TAG_BATCH = 14  # tagged-row specs a poll batch (56 registers; ``poll_rows_to_lds``)
# every mono source file: in every build's JIT cache key
_SOURCES = source_digest(".")


@dataclass(frozen=True)
class KdaPreBuild:
    tokens: int  # S
    qlen: int  # L, tokens a request
    nblocks: int  # AttnRes block sources (the prefix is one more)
    delta: bool
    state_len: int  # conv state entries: CONV_W - 1 + num_spec
    eps: float = 1e-5  # AttnRes norm
    out_eps: float = 1e-5  # input_layernorm
    onorm_eps: float = 1e-5
    lower_bound: float = -5.0
    timeline: bool = False
    write_idx: int = -1  # a block-write layer's block: the updated prefix stored there
    kda0: int = 0  # the first KDA task's CTA
    # Per-token recurrent-state snapshots (S*NH*64 KB a layer) stored
    # non-temporal + device scope: they stream out instead of sitting dirty in
    # L2 and draining at kernel end (~1.3 us a launch). Bit-exact.
    stream_states: bool = False
    # in_proj (s <= XT): group 1's first ``inproj`` K chunks (of 7) issued before
    # the XRDY poll (they land about as x does), the rest to 4 after x lands,
    # then after group 0. 1 GPU, 68 layers cold: 0 -> 3 is -1.5 us a layer
    inproj: int = 3
    # in_proj weights loaded as whole 128 B lines (8 rows x 128 B an instruction,
    # not 16 x 64 B), traded into the MFMA layout by DPP: same operands. A CU
    # streams 90 MB / 197 CTAs in 14.9 us so, 21.4 us in half lines (1 GPU)
    lines: bool = True
    # byte offset of the XRDY flags a 64 B line each (``layer.k1_xrdy_at()``);
    # 0: 8 B slots (8 CTAs' flags a line, polled by every CTA in the wait for x)
    xrdy_at: int = 0
    ring: bool = False  # ReplaySSM: the ring instead of a state a token
    # Token-major AttnRes (``tok_stages``; up to K1_TOK_ROWS rows, else the
    # 56-slice stages): 0 off, 1 / 2 / 3 ``tok_geom``'s layouts. Bit-exact.
    ar_tok: int = 0
    # AttnRes: every round's loads of the slices issued before their first
    # round's arithmetic (``slice_loads``). Bit-exact.
    ar_pre: bool = False
    # in_proj under the x copy (s <= XT; bit-exact, only when a load is issued):
    # ``x_ahead`` of group 1's K chunks (after its first ``inproj``) issued right
    # behind the x loads, before the x rows are stored to LDS: the stream runs
    # under the copy (``inproj`` + ``x_ahead`` <= 3 keeps the operands in flight
    # at today's count)
    x_ahead: int = 0
    # group 1's last K chunks issued 1: as group 0's operands retire (one after
    # each of its first chunks' MFMAs), 2: all before group 0's pass (once the
    # x rows are in LDS); 0: after its whole pass
    g1_early: int = 0


ABI = KernelAbi(
    (
        "prefix",
        "delta",
        "blocks",
        "blk_sm",
        "blk_sr",
        "ares_nw",
        "ares_qk",
        "in_nw",
        "w_in",
        "w_fb",
        "conv_w",
        "conv_st",
        "cs_seq",
        "cs_dim",
        "cs_tok",
        "a_log",
        "dt_bias",
        "on_w",
        "rstate",
        "rs_seq",
        "st_idx",
        "st_stride",
        "num_acc",
        "ring_kd",
        "ring_v",
        "ring_beta",
        "core_out",
        "scratch",
        "layer",
        "epoch",
        "health",
        "alarm",
        "tl",
    )
)


def scratch_layout(key: KdaPreBuild) -> dict:
    s, ns = key.tokens, key.nblocks + 1
    assert s % key.qlen == 0
    pairs = {
        "part": NA * s * ns * 2,
        "wgt": s * (ns + 1),
        "msq": NA * s,
        "xrdy": NA,
        "proj": s * NPROJ,
        "qk": s * NH * 2 * HD,
        "onrm": s * NH * NVCH,
    }
    # past the stock regions (none: K1's mains read the prefix from memory)
    pairs.update(tok_scratch_pairs(s, key.ar_tok, own=True))
    lay = pair_layout(pairs.items())
    end = max(o + n for o, n in lay.values())
    # the plain bf16 x rows (not pairs), 16 B aligned
    lay["x"] = ((end + 15) // 16 * 16, s * HIDDEN * 2)
    if key.xrdy_at:
        # the XRDY flags a 64 B line each, at ``layer.k1_xrdy_at()``: past every
        # launch's layout
        assert key.xrdy_at % 64 == 0 and key.xrdy_at >= lay["x"][0] + lay["x"][1]
        lay["xrdy"] = (key.xrdy_at, NA * 64)
    return lay


def scratch_bytes(key: KdaPreBuild) -> int:
    return max(o + n for o, n in scratch_layout(key).values())


TAG_SLOTS = 256  # a step's mailbox tags: epoch x 256 + a launch's slot


def step_tag(epoch, slot):
    """This launch's mailbox tag: the step's epoch (a device counter the runner
    bumps once a step, in the graph) and the launch's slot, so no step's or
    other launch's pair ever passes for this one's -- nothing is zeroed."""
    e = uniform(ld_i32(epoch, 0))
    return (e % (1 << 22)) * TAG_SLOTS + slot + 1


def vals_all(s, ns, extra=0):
    """Whether every (token, source)'s slice stays in LDS ``vals`` (else the
    prefix only; ``stage_mix`` re-reads the blocks), ``extra`` bytes beside it."""
    return s * ns * COLS * 4 + extra <= VALS_BYTES


def vals_words(s, ns, extra=0):
    return s * (ns if vals_all(s, ns, extra) else 1) * COLS


def ld_bf(ptr, i, cm=0):
    return fx.Float32(
        fx.BFloat16(
            bo.buffer_load(rsrc(ptr), i, vec_width=1, dtype=T.bf16, cache_modifier=cm)
        )
    )


def ld_bf4(ptr, i):
    """bf16 elements i .. i + 4 (i a multiple of 4) as four f32."""
    w = fx.Vector(bo.buffer_load(rsrc(ptr), i // 2, vec_width=2, dtype=T.i32))
    return [bf_lo(w[0]), bf_hi(w[0]), bf_lo(w[1]), bf_hi(w[1])]


def bf4_words(v):
    """Four f32 -> two words of packed bf16."""
    return fx.Vector.from_elements(v, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)


def ld_f32(ptr, i):
    return fx.Float32(bo.buffer_load(rsrc(ptr), i, vec_width=1, dtype=T.f32))


def bf16r(v):
    return fx.Float32(fx.Float32(v).to(fx.BFloat16))


def sigmoid(z):
    return fx.Float32(1.0) / (fx.Float32(1.0) + hw_exp2(z * fx.Float32(-LOG2E)))


def sigmoid_c(c, z):
    """K31_KDA_FASTSIG: v_rcp (1 ulp) instead of the IEEE division (div_scale / fmas /
    fixup + s_denorm_mode toggles); the stock sigmoid otherwise. Not bit-exact (FP32 1
    ulp)."""
    if c.get("kda_fastsig", False):
        return hw_rcp(fx.Float32(1.0) + hw_exp2(z * fx.Float32(-LOG2E)))
    return sigmoid(z)


def f32_of(w):
    return w.bitcast(fx.Float32)


def sum_polled(vals):
    acc = f32_of(vals[0][0])
    for k in range(1, len(vals)):
        acc = acc + f32_of(vals[k][0])
    return acc


# ---------------------------------------------------------------- attn CTAs
@traced
def stage_slice(c, task):
    """Columns 128 task ..: every token's sources into LDS ``vals`` (4 columns a
    thread), the prefix (+ delta) rounded to bf16 and stored back, per-(token,
    source) partial sum of squares and qk dot -> PART."""
    s, ns, nb, tid, lane = c["S"], c["NS"], c["NB"], c["tid"], c["lane"]
    a = c["args"]
    c0 = task * COLS
    n = s * ns * QC  # threads' work items
    for i in range_constexpr((n + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, n - 1)
        live = (tid + THREADS * i) < n
        row = e // QC  # (token, source)
        t = row // ns
        src = row % ns
        col = c0 + (e % QC) * 4
        is_pre = src == nb
        blk = ld_bf4(
            a["blocks"], t * a["blk_sm"] + fx.min(src, nb - 1) * a["blk_sr"] + col
        )
        pre = ld_bf4(a["prefix"], t * HIDDEN + col)
        if const_expr(c["delta"]):
            if const_expr(c.get("delta_lds") is not None):
                # the delta reduced into LDS first (K2a: the all-reduced o_proj)
                dl = [
                    fx.ptr_load(c["delta_lds"] + (t * COLS + (e % QC) * 4 + j))
                    for j in range(4)
                ]
            else:
                dl = ld_bf4(a["delta"], t * HIDDEN + col)
            if const_expr(c.get("reset", False)):
                # a block-write layer's MLP seam: the prefix restarts at the
                # attention's output (the input prefix is not read)
                pre = dl
            else:
                pre = [bf16r(pre[j] + dl[j]) for j in range(4)]
            if live & is_pre:
                bo.buffer_store(
                    bf4_words(pre), rsrc(a["prefix"]), (t * HIDDEN + col) // 2
                )
        if const_expr(c.get("write_idx", -1) >= 0):  # noqa: SIM102 (traced: `and` does not combine traced values)
            # the block-write layer's attention seam: the updated prefix is
            # block write_idx
            if live & is_pre:
                bo.buffer_store(
                    bf4_words(pre),
                    rsrc(a["blocks"]),
                    (t * a["blk_sm"] + c["write_idx"] * a["blk_sr"] + col) // 2,
                )
        v = [
            live.select(is_pre.select(pre[j], blk[j]), fx.Float32(0.0))
            for j in range(4)
        ]
        w = ld_bf4(a["ares_nw"], col)
        q = ld_bf4(a["ares_qk"], col)
        # a thread past the end holds a clamped copy of the last element: it
        # must not store (it raced the owner with zeros)
        if const_expr(c["vals_all"]):
            if live:
                for j in range_constexpr(4):
                    fx.ptr_store(v[j], c["vals"] + (row * COLS + (e % QC) * 4 + j))
        else:
            if live & is_pre:
                for j in range_constexpr(4):
                    fx.ptr_store(v[j], c["vals"] + (t * COLS + (e % QC) * 4 + j))
        sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]
        dt = (
            v[0] * (w[0] * q[0])
            + v[1] * (w[1] * q[1])
            + v[2] * (w[2] * q[2])
            + v[3] * (w[3] * q[3])
        )
        sq = butterfly(sq, (16, 8, 4, 2, 1))
        dt = butterfly(dt, (16, 8, 4, 2, 1))
        if live & (lane % 32 == 0):
            at = ((task * s + t) * ns + src) * 2
            c["put"](c["part"], at, sq)
            c["put"](c["part"], at + 1, dt)
    gpu.barrier()


@traced
def stage_gate(c, t):
    """Token t: the 56 slices' partials -> source weights e_s and their sum."""
    s, ns, tid, lane, wave, red = (
        c["S"],
        c["NS"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["red"],
    )
    nq = ns * 2
    # WGT pairs a token (``wst`` > ns + 1: a token's weights a 64 B line of
    # their own; read here, not in a traced branch)
    wst = c.get("wst", ns + 1)
    # a run's block-write row (``run.RunBuild.bw``): its last source is none
    bw = c.get("bw")
    live_ns = ns
    if const_expr(bw is not None):
        live_ns = fx.Int32(ns) - bw
    if tid < 8 * nq:
        g = tid // nq
        q = tid % nq
        vals = c["poll"](
            [(c["part"], (((g * GSL + k) * s + t) * ns) * 2 + q, 1) for k in range(GSL)]
        )
        fx.ptr_store(sum_polled(vals), red + (g * nq + q))
    gpu.barrier()
    if wave == 0:
        src = fx.min(lane, ns - 1)
        sq = fx.ptr_load(red + src * 2)
        dt = fx.ptr_load(red + src * 2 + 1)
        for g in range_constexpr(1, 8):
            sq = sq + fx.ptr_load(red + (g * nq + src * 2))
            dt = dt + fx.ptr_load(red + (g * nq + src * 2 + 1))
        rstd = hw_rsq(sq * fx.Float32(1.0 / HIDDEN) + fx.Float32(c["eps"]))
        logit = dt * rstd * fx.Float32(LOG2E)
        logit = (lane < live_ns).select(logit, fx.Float32(-3.0e38))
        m = wave_max(logit)
        ex = (lane < live_ns).select(hw_exp2(logit - m), fx.Float32(0.0))
        den = butterfly(ex, (32, 16, 8, 4, 2, 1))
        if lane < ns:
            c["put"](c["wgt"], t * wst + lane, ex)
        if lane == 0:
            c["put"](c["wgt"], t * wst + ns, den)
    gpu.barrier()


def mix_src(c, t, src, cc, c0):
    """Token t's source ``src``, slice columns cc .. cc + 4: from ``vals``, or
    (prefix only in LDS) a block re-read from ``blocks`` -- the same bf16 values
    ``stage_slice`` read."""
    if const_expr(c["vals_all"]):
        return [
            fx.ptr_load(c["vals"] + ((t * c["NS"] + src) * COLS + cc + j))
            for j in range(4)
        ]
    if const_expr(src == c["NB"]):
        return [fx.ptr_load(c["vals"] + (t * COLS + cc + j)) for j in range(4)]
    a = c["args"]
    col = c0 + cc
    return ld_bf4(a["blocks"], t * a["blk_sm"] + src * a["blk_sr"] + col)


def native_ix(chunk, token, k):
    """BF16 index in [chunk, pair, K group, odd, token, 8].

    A lane reads eight BF16s. In each row of 16 lanes the low half holds
    the even MFMA operand, the high half the odd operand. Move that upper
    half down with DPP. Only accumulator columns 0..7 are needed for C1.
    """
    return (
        chunk * 1024
        + (k // 64) * 512
        + ((k % 32) // 8) * 128
        + (k // 32 % 2) * 64
        + token * 8
        + k % 8
    )


def native_odd(x):
    return fx.Vector.from_elements(
        [
            fx.Int32(update_dpp_i32(x[i], x[i], 0x108, 0xF, 0x3, False))
            for i in range(4)
        ],
        fx.Int32,
    )


def ahead_index(task, t):
    """[slice in group, group, token] for 56 slices and eight tokens."""
    return ahead_partial(task % GSL, task // GSL, t)


def ahead_partial(k, g, t):
    return (k * 8 + g) * 8 + t


def ahead_read(k, lane):
    """One contiguous Wave64 read per slice in the original fold order."""
    return k * 64 + lane


@traced
def stage_mix(c, task, hold=None):
    """Columns 128 task ..: the softmax mix of the sources (4 columns a thread,
    16 tokens a round), its sum of squares (MSQ), every slice's -> rstd, then
    x = mixed rstd w -> the normalized rows, and the slice's XRDY flag."""
    coalesce = c.get("ar_coalesce", False) if hold is not None else False
    split = c.get("moment_poll", False) if coalesce else False
    s, ns, tid, lane, red = c["S"], c["NS"], c["tid"], c["lane"], c["red"]
    a = c["args"]
    c0 = task * COLS
    nw = s * (ns + 1)
    assert nw <= MSQ0 and 8 * s <= THREADS
    # read here, not in a traced branch (a method call on ``c`` there makes
    # FlyDSL carry ``c`` as branch state)
    k2_regs = c.get("k2_regs", 0)
    tag_x = c.get("tag_x", False)
    native = c.get("native_x", False)
    xp = c.get("xpad", 1)  # (KdaPreBuild.xrdy_at / the run kernel) pairs an XRDY slot
    wst = c.get("wst", ns + 1)  # WGT pairs a token
    early_w = c.get("waits", False)
    if const_expr(early_w):
        # (layer.OPT_WAITS) the norm weight's load in flight across the
        # stage's polls, not a memory round trip behind the MSQ poll
        wn_w = fx.Vector(
            bo.buffer_load(
                rsrc(a["in_nw"]), (c0 + (tid % QC) * 4) // 2, vec_width=2, dtype=T.i32
            )
        )
    # a run's block-write row (``run.RunBuild.bw``): its last source is none
    bw = c.get("bw")
    assert bw is None or c["vals_all"]
    # The ahead path keeps all source words in registers and computes
    # the full gate locally. Its weights already occupy these LDS words.
    if const_expr(hold is None):
        for i in range_constexpr((nw + THREADS - 1) // THREADS):
            w = tid + THREADS * i
            if w < nw:
                if const_expr(wst != ns + 1):
                    v = c["poll"](
                        [(c["wgt"], (w // (ns + 1)) * wst + w % (ns + 1), 1)]
                    )[0][0]
                else:
                    v = c["poll"]([(c["wgt"], w, 1)])[0][0]
                fx.ptr_store(f32_of(v), red + w)
    gpu.barrier()
    tpr = THREADS // QC  # tokens a round
    cc = (tid % QC) * 4
    rounds = []
    for rr in range_constexpr((s + tpr - 1) // tpr):
        tr = rr * tpr + tid // QC
        mine = tr < s
        t = fx.min(tr, s - 1)
        mixed = [fx.Float32(0.0) for _ in range(4)]
        for src in range_constexpr(ns):
            wt = fx.ptr_load(red + (t * (ns + 1) + src))
            if const_expr(hold is None):
                v = mix_src(c, t, src, cc, c0)
            else:
                v = f4(hold[src])
            if const_expr(bw is not None and src == ns - 1):
                # (a select, not a zero weight: -0 + 0 is not -0)
                more = [mixed[j] + wt * v[j] for j in range(4)]
                mixed = [(bw != 0).select(mixed[j], more[j]) for j in range(4)]
            else:
                mixed = [mixed[j] + wt * v[j] for j in range(4)]
        den = fx.ptr_load(red + (t * (ns + 1) + ns))
        mixed = [mixed[j] / den for j in range(4)]
        sq = (
            mixed[0] * mixed[0]
            + mixed[1] * mixed[1]
            + mixed[2] * mixed[2]
            + mixed[3] * mixed[3]
        )
        sq = ordered_sum(c, sq, (16, 8, 4, 2, 1))
        if mine & (lane % 32 == 0):
            at = ahead_index(task, t) if coalesce else task * s + t
            c["put"](c["msq"], at, sq)
        rounds.append((mine, t, mixed))
    # For eight rows only waves 0..3 publish MSQ. Wave 6 can start
    # polling all 56 current-generation slices as they arrive. The
    # partial sums use a disjoint LDS region. Retain the barrier below
    # before any wave consumes those sums.
    if const_expr(not split):
        gpu.barrier()
    reader = tid - 6 * 64 if split else tid
    if (reader >= 0) & (reader < 8 * s):
        g = reader // s
        tt = reader % s
        if const_expr(coalesce):
            vals = c["poll"]([(c["msq"], ahead_read(k, reader), 1) for k in range(GSL)])
        else:
            vals = c["poll"](
                [(c["msq"], (g * GSL + k) * s + tt, 1) for k in range(GSL)]
            )
        fx.ptr_store(sum_polled(vals), red + (MSQ0 + g * s + tt))
    gpu.barrier()
    if const_expr(early_w):
        wn = [bf_lo(wn_w[0]), bf_hi(wn_w[0]), bf_lo(wn_w[1]), bf_hi(wn_w[1])]
    else:
        wn = ld_bf4(a["in_nw"], c0 + cc)
    for mine, t, mixed in rounds:
        tot = fx.ptr_load(red + (MSQ0 + t))
        for g in range_constexpr(1, 8):
            tot = tot + fx.ptr_load(red + (MSQ0 + g * s + t))
        r = hw_rsq(tot * fx.Float32(1.0 / HIDDEN) + fx.Float32(c["out_eps"]))
        y = [mixed[j] * r * wn[j] for j in range(4)]
        xw = bf4_words(y)
        if mine:
            if const_expr(native):
                at = native_ix(task, t, cc) // 2
            else:
                at = (t * HIDDEN + c0 + cc) // 2
            if const_expr(tag_x and k2_regs != 2):
                # Only the tagged router needs the original BF16 pairs.
                c["put_words"](c["xt"], at, [xw[0], xw[1]])
            # Preserve XT addressing above. The X readers still acquire
            # one XRDY per 128 columns after the same publication drain.
            put_at = native_ix(task, t, cc) // 2 if k2_regs else at
            bo.buffer_store(xw, rsrc(c["xbuf"]), put_at, cache_modifier=CM_DEV)
    publish(c["put"], c["xrdy"], task * xp, fx.Int32(1), tid == 0)
    gpu.barrier()


# ---------------------------------------------------------------- AttnRes preload
# (``KdaPreBuild.ar_pre``; K2's ``layer.OPT_PRELOAD`` for K1's seam)
# ``stage_slice`` loads a round's words, uses them, stores the prefix, then loads
# the next round's: a round pays the memory latency (the stores keep the
# compiler from hoisting the loads). Here every round's loads are issued first.


def slice_loads(c, task):
    """``stage_slice``'s loads of slice ``task``, every round's: block, prefix
    and delta words, then the round-invariant ares_nw / ares_qk words (a live
    thread's columns are the same every round: THREADS % QC == 0)."""
    s, ns, nb, tid = c["S"], c["NS"], c["NB"], c["tid"]
    a = c["args"]
    c0 = task * COLS
    n = s * ns * QC
    blk, pre, dl = [], [], []
    for i in range(-(-n // THREADS)):
        e = fx.min(tid + THREADS * i, n - 1)
        row = e // QC
        t = row // ns
        src = row % ns
        col = c0 + (e % QC) * 4
        blk.append(
            raw4(a["blocks"], t * a["blk_sm"] + fx.min(src, nb - 1) * a["blk_sr"] + col)
        )
        pre.append(raw4(a["prefix"], t * HIDDEN + col))
        if c["delta"]:
            dl.append(raw4(a["delta"], t * HIDDEN + col))
    col0 = c0 + (fx.min(tid, n - 1) % QC) * 4
    return {
        "blk": blk,
        "pre": pre,
        "dl": dl,
        "w": raw4(a["ares_nw"], col0),
        "q": raw4(a["ares_qk"], col0),
    }


@traced
def stage_slice_pre(c, task, ld):
    """``stage_slice`` (the delta from memory) on the preloaded words ``ld``
    (``slice_loads``): the same arithmetic and order."""
    s, ns, nb, tid, lane = c["S"], c["NS"], c["NB"], c["tid"], c["lane"]
    a = c["args"]
    assert c.get("delta_lds") is None and not c.get("reset", False)
    write_idx = c.get("write_idx", -1)
    c0 = task * COLS
    n = s * ns * QC
    w = f4(ld["w"])
    q = f4(ld["q"])
    for i in range_constexpr((n + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, n - 1)
        live = (tid + THREADS * i) < n
        row = e // QC
        t = row // ns
        src = row % ns
        col = c0 + (e % QC) * 4
        is_pre = src == nb
        blk = f4(ld["blk"][i])
        pre = f4(ld["pre"][i])
        if const_expr(c["delta"]):
            dl = f4(ld["dl"][i])
            pre = [bf16r(pre[j] + dl[j]) for j in range(4)]
            if live & is_pre:
                bo.buffer_store(
                    bf4_words(pre), rsrc(a["prefix"]), (t * HIDDEN + col) // 2
                )
        if const_expr(write_idx >= 0):  # noqa: SIM102
            if live & is_pre:
                bo.buffer_store(
                    bf4_words(pre),
                    rsrc(a["blocks"]),
                    (t * a["blk_sm"] + write_idx * a["blk_sr"] + col) // 2,
                )
        v = [
            live.select(is_pre.select(pre[j], blk[j]), fx.Float32(0.0))
            for j in range(4)
        ]
        if const_expr(c["vals_all"]):
            if live:
                for j in range_constexpr(4):
                    fx.ptr_store(v[j], c["vals"] + (row * COLS + (e % QC) * 4 + j))
        else:
            if live & is_pre:
                for j in range_constexpr(4):
                    fx.ptr_store(v[j], c["vals"] + (t * COLS + (e % QC) * 4 + j))
        sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]
        dt = (
            v[0] * (w[0] * q[0])
            + v[1] * (w[1] * q[1])
            + v[2] * (w[2] * q[2])
            + v[3] * (w[3] * q[3])
        )
        sq = butterfly(sq, (16, 8, 4, 2, 1))
        dt = butterfly(dt, (16, 8, 4, 2, 1))
        if live & (lane % 32 == 0):
            at = ((task * s + t) * ns + src) * 2
            c["put"](c["part"], at, sq)
            c["put"](c["part"], at + 1, dt)
    gpu.barrier()


# ---------------------------------------------------------------- token-major
# (``KdaPreBuild.ar_tok`` / ``layer.OPT_AR_TOK``, <= TOK_ROWS rows)
# The same AttnRes, a token's row on the attn CTAs of one XCD (CTA b runs on XCD
# b % 8) instead of a 128-column slice of every token on one CTA: token t's CTA
# m is t + T m. x is bit-equal: a slice's partial is the same threads' sum and
# 32-lane butterfly, 7 slices in order, 8 groups in order.
#   mode 1  one CTA a token: it also sums its 56 slices' partials (no hand-off)
#   mode 2  the token's 7 (3 past 8 rows) CTAs each slice 8 (19) slices -> PART;
#           the main (CTA t) gates, mixes and norms the whole row (no WGT, no
#           MSQ). Its updated prefix: from memory (``tk_own``: it reads prefix
#           and delta, and stores the sum once the slices are done), else the
#           slicing CTAs' columns as tagged pairs (PFX)
#   mode 3  as 2, the main not slicing: 6 (2) helpers of 10 (28) slices
#   mode 4  split mix: each of the token's CTAs gates its token itself (PART
#           polled by the 7, one token each) and mixes its own slices from LDS;
#           MSQ among the token's CTAs (no WGT, no PFX)
TOK_ROWS = 16
# K1 keeps the 56-slice stages past 8 rows: with their loads issued first
# (``ar_pre``) they are the faster ones there (16 rows, 4 blocks, 8-GPU chain:
# -2.3 us a launch against -0.9 with mode 3)
K1_TOK_ROWS = 8
MIX_ROUNDS = 4  # a main's threads over its row: 16 slices a round
WG0 = 512  # red: the softmax weights e_s, then their sum
MS0 = 640  # red: the mixed row's sum of squares a slice
MG0 = 704  # red: ... a group of 7 slices


def tok_on(s, mode):
    return bool(mode) and s <= TOK_ROWS


def tok_geom(s, mode):
    """(token slots T, slicing CTAs a token, the first one's index, slices
    each): token t's CTA m is t + T m."""
    slots = 8 if s <= 8 else 16
    if mode == 1:
        return slots, 1, 0, NA
    m = NA // slots - (mode == 3)
    return slots, m, int(mode == 3), -(-NA // m)


def tok_pfx(c):
    """The mains get the updated prefix as tagged pairs."""
    return c["ar_tok"] in (2, 3) and not c.get("tk_own", False)


def tok_xflags(s, mode):
    """XRDY flags x's consumers wait for."""
    return s if tok_on(s, mode) and mode != 4 else NA


def tok_scratch_pairs(s, mode, own=False):
    """The token-major stage's own mailbox region (tagged pairs)."""
    on = tok_on(s, mode) and mode in (2, 3) and not own
    return {"pfx": s * HIDDEN // 2} if on else {}


def tok_lds_words(s, ns, mode):
    """f32 words of LDS a mode 1 main keeps: its 56 slices' partials, then its
    updated prefix row."""
    return NA * ns * 2 + HIDDEN if tok_on(s, mode) and mode == 1 else 1


def tok_vals_words(s, ns, mode):
    """f32 words of ``vals`` a mode 4 CTA keeps: its slices' sources."""
    if not (tok_on(s, mode) and mode == 4):
        return 1
    return tok_geom(s, mode)[3] * ns * COLS


def raw4(ptr, i):
    """bf16 elements i .. i + 4 as two raw words (``ld_bf4``'s load)."""
    return fx.Vector(bo.buffer_load(rsrc(ptr), i // 2, vec_width=2, dtype=T.i32))


def f4(w):
    return [bf_lo(w[0]), bf_hi(w[0]), bf_lo(w[1]), bf_hi(w[1])]


def tslice_round(c, t, mi, i):
    """Round i's loads of ``stage_tslice`` (raw words)."""
    s, ns, nb, tid = c["S"], c["NS"], c["NB"], c["tid"]
    a = c["args"]
    per = tok_geom(s, c["ar_tok"])[3]
    n = per * ns * QC
    e = fx.min(tid + THREADS * i, n - 1)
    row = e // QC
    sl = fx.min(mi * per + row // ns, NA - 1)
    src = row % ns
    col = sl * COLS + (e % QC) * 4
    ld = {
        "blk": raw4(
            a["blocks"], t * a["blk_sm"] + fx.min(src, nb - 1) * a["blk_sr"] + col
        ),
        "w": raw4(a["ares_nw"], col),
        "q": raw4(a["ares_qk"], col),
    }
    if not c.get("reset", False):
        ld["pre"] = raw4(a["prefix"], t * HIDDEN + col)
    if c["delta"] and c.get("delta_lds") is None:
        ld["dl"] = raw4(a["delta"], t * HIDDEN + col)
    return ld


def tslice_loads(c, t, mi):
    """Every round's loads of ``stage_tslice`` (``ar_pre``)."""
    per = tok_geom(c["S"], c["ar_tok"])[3]
    n = per * c["NS"] * QC
    return [tslice_round(c, t, mi, i) for i in range(-(-n // THREADS))]


@traced
def stage_tslice(c, t, mi, ld=None):
    """Token t's slices mi per .. (128 columns each; ``stage_slice`` with the
    work item a (slice, source) of one token): the prefix (+ delta) rounded to
    bf16 and stored back (``tk_own``: the main does), and to the main (PFX;
    mode 1: its LDS row; mode 4: every source into ``vals``); a (slice,
    source)'s partial sum of squares and qk dot -> PART (mode 1: LDS)."""
    s, ns, nb, tid, lane = c["S"], c["NS"], c["NB"], c["tid"], c["lane"]
    a = c["args"]
    mode = c["ar_tok"]
    local = mode == 1
    keep = mode == 4
    own = c.get("tk_own", False) and mode in (2, 3)
    pfx = tok_pfx(c)
    reset = c.get("reset", False)
    dlds = c.get("delta_lds")
    write_idx = c.get("write_idx", -1)
    given = ld is not None
    per = tok_geom(s, mode)[3]
    n = per * ns * QC
    for i in range_constexpr((n + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, n - 1)
        row = e // QC  # (slice, source)
        sll = row // ns
        sl = mi * per + sll
        live = ((tid + THREADS * i) < n) & (sl < NA)
        sl = fx.min(sl, NA - 1)
        src = row % ns
        qd = (e % QC) * 4
        col = sl * COLS + qd
        is_pre = src == nb
        if const_expr(given):  # noqa: SIM108 - compile-time guard
            w4 = ld[i]
        else:
            w4 = tslice_round(c, t, mi, i)
        blk = f4(w4["blk"])
        if const_expr(c["delta"]):
            if const_expr(dlds is not None):
                dl = [fx.ptr_load(dlds + (sll * COLS + qd + j)) for j in range(4)]
            else:
                dl = f4(w4["dl"])
            if const_expr(reset):
                pre = dl
            else:
                pre = f4(w4["pre"])
                pre = [bf16r(pre[j] + dl[j]) for j in range(4)]
            if const_expr(not own):  # noqa: SIM102
                if live & is_pre:
                    bo.buffer_store(
                        bf4_words(pre), rsrc(a["prefix"]), (t * HIDDEN + col) // 2
                    )
        else:
            pre = f4(w4["pre"])
        if const_expr(write_idx >= 0 and not own):  # noqa: SIM102
            if live & is_pre:
                bo.buffer_store(
                    bf4_words(pre),
                    rsrc(a["blocks"]),
                    (t * a["blk_sm"] + write_idx * a["blk_sr"] + col) // 2,
                )
        if const_expr(local):  # noqa: SIM102 - compile-time guard
            if live & is_pre:
                for j in range_constexpr(4):
                    fx.ptr_store(pre[j], c["tk_prow"] + (col + j))
        if const_expr(pfx):  # noqa: SIM102 - compile-time guard
            if live & is_pre:
                pw = bf4_words(pre)
                c["put_words"](c["pfx"], (t * HIDDEN + col) // 2, [pw[0], pw[1]])
        v = [
            live.select(is_pre.select(pre[j], blk[j]), fx.Float32(0.0))
            for j in range(4)
        ]
        if const_expr(keep):  # noqa: SIM102 - compile-time guard
            if live:
                for j in range_constexpr(4):
                    fx.ptr_store(v[j], c["vals"] + (row * COLS + qd + j))
        w = f4(w4["w"])
        q = f4(w4["q"])
        sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]
        dt = (
            v[0] * (w[0] * q[0])
            + v[1] * (w[1] * q[1])
            + v[2] * (w[2] * q[2])
            + v[3] * (w[3] * q[3])
        )
        sq = butterfly(sq, (16, 8, 4, 2, 1))
        dt = butterfly(dt, (16, 8, 4, 2, 1))
        if live & (lane % 32 == 0):
            if const_expr(local):
                fx.ptr_store(sq, c["tk_part"] + ((sl * ns + src) * 2))
                fx.ptr_store(dt, c["tk_part"] + ((sl * ns + src) * 2 + 1))
            else:
                at = ((sl * s + t) * ns + src) * 2
                c["put"](c["part"], at, sq)
                c["put"](c["part"], at + 1, dt)
    gpu.barrier()


def tmix_cols(c):
    """A main's (live, first column) a mix round: slice 16 r + its half wave,
    4 columns a thread."""
    tid = c["tid"]
    out = []
    for r in range(MIX_ROUNDS):
        sl = 16 * r + tid // QC
        out.append((sl < NA, fx.min(sl, NA - 1) * COLS + (tid % QC) * 4))
    return out


def tmix_loads(c, t):
    """The main's loads that need no hand-off: token t's block rows and the
    output norm weight at its mix columns; ``tk_own``: its prefix and delta."""
    a = c["args"]
    cols = tmix_cols(c)
    out = {
        "blk": [
            [
                raw4(a["blocks"], t * a["blk_sm"] + src * a["blk_sr"] + col)
                for src in range(c["NB"])
            ]
            for _, col in cols
        ],
        "wn": [raw4(a["in_nw"], col) for _, col in cols],
    }
    if c.get("tk_own", False):
        assert c.get("delta_lds") is None
        if not c.get("reset", False):
            out["pre"] = [raw4(a["prefix"], t * HIDDEN + col) for _, col in cols]
        if c["delta"]:
            out["dl"] = [raw4(a["delta"], t * HIDDEN + col) for _, col in cols]
    return out


@traced
def stage_tgate(c, t):
    """Token t's gate on its own CTA: ``stage_gate`` with the weights kept in
    LDS. PFX builds: in the same batch as the partials, the updated prefix at
    the thread's mix columns (returned)."""
    s, ns, tid, lane, wave, red = (
        c["S"],
        c["NS"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["red"],
    )
    nq = ns * 2
    g = fx.min(tid // nq, 7)
    q = tid % nq
    pw = None
    if const_expr(c["ar_tok"] == 1):
        if tid < 8 * nq:
            acc = fx.ptr_load(c["tk_part"] + ((g * GSL) * ns * 2 + q))
            for k in range_constexpr(1, GSL):
                acc = acc + fx.ptr_load(c["tk_part"] + ((g * GSL + k) * ns * 2 + q))
            fx.ptr_store(acc, red + (g * nq + q))
    elif const_expr(tok_pfx(c)):
        got = c["poll"](
            [(c["pfx"], (t * HIDDEN + col) // 2, 2) for _, col in tmix_cols(c)]
            + [
                (c["part"], (((g * GSL + k) * s + t) * ns) * 2 + q, 1)
                for k in range(GSL)
            ]
        )
        pw = got[:MIX_ROUNDS]
        if tid < 8 * nq:
            fx.ptr_store(sum_polled(got[MIX_ROUNDS:]), red + (g * nq + q))
    else:
        if tid < 8 * nq:
            vals = c["poll"](
                [
                    (c["part"], (((g * GSL + k) * s + t) * ns) * 2 + q, 1)
                    for k in range(GSL)
                ]
            )
            fx.ptr_store(sum_polled(vals), red + (g * nq + q))
    gpu.barrier()
    if wave == 0:
        src = fx.min(lane, ns - 1)
        sq = fx.ptr_load(red + src * 2)
        dt = fx.ptr_load(red + src * 2 + 1)
        for gg in range_constexpr(1, 8):
            sq = sq + fx.ptr_load(red + (gg * nq + src * 2))
            dt = dt + fx.ptr_load(red + (gg * nq + src * 2 + 1))
        rstd = hw_rsq(sq * fx.Float32(1.0 / HIDDEN) + fx.Float32(c["eps"]))
        logit = dt * rstd * fx.Float32(LOG2E)
        logit = (lane < ns).select(logit, fx.Float32(-3.0e38))
        m = wave_max(logit)
        ex = (lane < ns).select(hw_exp2(logit - m), fx.Float32(0.0))
        den = butterfly(ex, (32, 16, 8, 4, 2, 1))
        if lane < ns:
            fx.ptr_store(ex, red + (WG0 + lane))
        if lane == 0:
            fx.ptr_store(den, red + (WG0 + ns))
    gpu.barrier()
    return pw


@traced
def stage_tmix(c, t, ld, pw):
    """Token t's main: ``stage_mix`` over the whole row (4 columns a thread, 16
    slices a round), the slices' sums of squares through LDS in ``stage_mix``'s
    order, then bf16 x = mixed rstd w -> the plain x row (and the tagged one),
    and the token's XRDY flag; ``tk_own``: then the updated prefix stored."""
    ns, nb, tid, lane, red = c["NS"], c["NB"], c["tid"], c["lane"], c["red"]
    a = c["args"]
    xp = c.get("xpad", 1)
    assert 8 * ns * 2 <= WG0 and WG0 + ns < MS0 and MS0 + NA <= MG0
    tag_x = c.get("tag_x", False)
    native = c.get("native_x", False)
    assert not native or (not tag_x and nb == 0 and c["S"] == 8)
    local = c["ar_tok"] == 1
    own = c.get("tk_own", False)
    reset = c.get("reset", False)
    write_idx = c.get("write_idx", -1)
    cols = tmix_cols(c)
    rounds = []
    prs = []
    for r in range_constexpr(MIX_ROUNDS):
        mine, col = cols[r]
        if const_expr(local):
            pv = [fx.ptr_load(c["tk_prow"] + (col + j)) for j in range(4)]
        elif const_expr(own):
            if const_expr(c["delta"]):
                d4 = f4(ld["dl"][r])
                if const_expr(reset):
                    pv = d4
                else:
                    p4 = f4(ld["pre"][r])
                    pv = [bf16r(p4[j] + d4[j]) for j in range(4)]
            else:
                pv = f4(ld["pre"][r])
        else:
            pv = f4(pw[r])
        if const_expr(nb == 0):
            # A single source has probability one at layer zero.
            mixed = pv
        else:
            mixed = [fx.Float32(0.0) for _ in range(4)]
            for src in range_constexpr(ns):
                wt = fx.ptr_load(red + (WG0 + src))
                if const_expr(src < nb):  # noqa: SIM108 - compile-time guard
                    v = f4(ld["blk"][r][src])
                else:
                    v = pv
                mixed = [mixed[j] + wt * v[j] for j in range(4)]
            den = fx.ptr_load(red + (WG0 + ns))
            mixed = [mixed[j] / den for j in range(4)]
        sq = (
            mixed[0] * mixed[0]
            + mixed[1] * mixed[1]
            + mixed[2] * mixed[2]
            + mixed[3] * mixed[3]
        )
        sq = butterfly(sq, (16, 8, 4, 2, 1))
        if mine & (lane % 32 == 0):
            fx.ptr_store(sq, red + (MS0 + col // COLS))
        rounds.append((mine, col, mixed))
        prs.append(pv)
    gpu.barrier()
    if tid < 8:
        acc = fx.ptr_load(red + (MS0 + tid * GSL))
        for k in range_constexpr(1, GSL):
            acc = acc + fx.ptr_load(red + (MS0 + tid * GSL + k))
        fx.ptr_store(acc, red + (MG0 + tid))
    gpu.barrier()
    tot = fx.ptr_load(red + MG0)
    for g in range_constexpr(1, 8):
        tot = tot + fx.ptr_load(red + (MG0 + g))
    rs = hw_rsq(tot * fx.Float32(1.0 / HIDDEN) + fx.Float32(c["out_eps"]))
    for r in range_constexpr(MIX_ROUNDS):
        mine, col, mixed = rounds[r]
        wn = f4(ld["wn"][r])
        xw = bf4_words([mixed[j] * rs * wn[j] for j in range(4)])
        if mine:
            if const_expr(native):
                at = native_ix(col // COLS, t, col % COLS) // 2
            else:
                at = (t * HIDDEN + col) // 2
            if const_expr(tag_x):
                c["put_words"](c["xt"], at, [xw[0], xw[1]])
            bo.buffer_store(xw, rsrc(c["xbuf"]), at, cache_modifier=CM_DEV)
    publish(c["put"], c["xrdy"], t * xp, fx.Int32(1), tid == 0)
    gpu.barrier()
    if const_expr(own):
        # the slices are done with the input prefix (their partials landed)
        for r in range_constexpr(MIX_ROUNDS):
            mine, col, _ = rounds[r]
            pwd = bf4_words(prs[r])
            if const_expr(c["delta"]):  # noqa: SIM102
                if mine:
                    bo.buffer_store(pwd, rsrc(a["prefix"]), (t * HIDDEN + col) // 2)
            if const_expr(write_idx >= 0):  # noqa: SIM102
                if mine:
                    bo.buffer_store(
                        pwd,
                        rsrc(a["blocks"]),
                        (t * a["blk_sm"] + write_idx * a["blk_sr"] + col) // 2,
                    )


@traced
def stage_smix(c, t, mm):
    """Mode 4, token t's CTA mm: ``stage_mix`` over its own slices of the one
    token (the weights its own gate's, in LDS), the slices' sums of squares
    through MSQ among the token's CTAs, x and the CTA's XRDY flag."""
    s, ns, tid, lane, red = c["S"], c["NS"], c["tid"], c["lane"], c["red"]
    a = c["args"]
    xp = c.get("xpad", 1)
    tag_x = c.get("tag_x", False)
    per = tok_geom(s, c["ar_tok"])[3]
    n = per * QC
    cc = (tid % QC) * 4
    rounds = []
    for r in range_constexpr((n + THREADS - 1) // THREADS):
        e = tid + THREADS * r
        sll = fx.min(e // QC, per - 1)
        mine = (e < n) & (mm * per + sll < NA)
        sl = fx.min(mm * per + sll, NA - 1)
        mixed = [fx.Float32(0.0) for _ in range(4)]
        for src in range_constexpr(ns):
            wt = fx.ptr_load(red + (WG0 + src))
            v = [
                fx.ptr_load(c["vals"] + ((sll * ns + src) * COLS + cc + j))
                for j in range(4)
            ]
            mixed = [mixed[j] + wt * v[j] for j in range(4)]
        den = fx.ptr_load(red + (WG0 + ns))
        mixed = [mixed[j] / den for j in range(4)]
        sq = (
            mixed[0] * mixed[0]
            + mixed[1] * mixed[1]
            + mixed[2] * mixed[2]
            + mixed[3] * mixed[3]
        )
        sq = butterfly(sq, (16, 8, 4, 2, 1))
        if mine & (lane % 32 == 0):
            c["put"](c["msq"], sl * s + t, sq)
        rounds.append((mine, sl * COLS + cc, mixed))
    gpu.barrier()
    if tid < 8:
        vals = c["poll"]([(c["msq"], (tid * GSL + k) * s + t, 1) for k in range(GSL)])
        fx.ptr_store(sum_polled(vals), red + (MG0 + tid))
    gpu.barrier()
    tot = fx.ptr_load(red + MG0)
    for g in range_constexpr(1, 8):
        tot = tot + fx.ptr_load(red + (MG0 + g))
    rs = hw_rsq(tot * fx.Float32(1.0 / HIDDEN) + fx.Float32(c["out_eps"]))
    for mine, col, mixed in rounds:
        wn = ld_bf4(a["in_nw"], col)
        xw = bf4_words([mixed[j] * rs * wn[j] for j in range(4)])
        if mine:
            at = (t * HIDDEN + col) // 2
            if const_expr(tag_x):
                c["put_words"](c["xt"], at, [xw[0], xw[1]])
            bo.buffer_store(xw, rsrc(c["xbuf"]), at, cache_modifier=CM_DEV)
    publish(c["put"], c["xrdy"], c["bid"] * xp, fx.Int32(1), tid == 0)
    gpu.barrier()


# Shared TP8 joins. One helper per token per seam for immutable blocks.
# A lane handles two adjacent four-column quads. The two butterflies
# cover the original offsets 16,8,4,2. Add the two results for offset 1.
def ar8_col(wave, lane, it):
    return (wave * 8 + it * 4 + lane // 16) * COLS + (lane % 16) * 8


def ar8_raw(p, col, cm=0):
    return fx.Vector(
        bo.buffer_load(rsrc(p), col // 2, vec_width=4, dtype=T.i32, cache_modifier=cm)
    )


def ar8_val(x, k):
    return bf_hi(x[k // 2]) if k % 2 else bf_lo(x[k // 2])


def ar8_sq(x):
    sums = []
    for j in (0, 4):
        sq = (
            x[j] * x[j]
            + x[j + 1] * x[j + 1]
            + x[j + 2] * x[j + 2]
            + x[j + 3] * x[j + 3]
        )
        sums.append(butterfly(sq, (8, 4, 2, 1)))
    return sums[0] + sums[1]


def ar8_dt(x, w, q):
    dots = []
    for j in (0, 4):
        z = [x[k] * (ar8_val(w, k) * ar8_val(q, k)) for k in range(j, j + 4)]
        dots.append(butterfly(z[0] + z[1] + z[2] + z[3], (8, 4, 2, 1)))
    return dots[0] + dots[1]


def ahead_all(x, lane):
    """Fold the eight groups in order. Only lanes 0..7 consume results."""
    acc = x
    for g in range_constexpr(1, 8):
        acc = acc + f32_of(lane_gather(x.bitcast(fx.Int32), g * 8 + lane % 8))
    return acc


def ahead_logit(ss, dt, eps):
    r = hw_rsq(ss * fx.Float32(1.0 / HIDDEN) + fx.Float32(eps))
    return dt * r * fx.Float32(LOG2E)


@traced
def ahead_static(a, red, ahead, put, t, lane, wave, nb, origin=0):
    if wave < 7:
        cols = [ar8_col(wave, lane, it) for it in range(2)]
        norm = [ar8_raw(a["ares_nw"], col) for col in cols]
        query = [ar8_raw(a["ares_qk"], col) for col in cols]
        vals = [
            [
                ar8_raw(
                    a["blocks"],
                    t * a["blk_sm"] + (s + origin) * a["blk_sr"] + col,
                    CM_DEV if origin else 0,
                )
                for col in cols
            ]
            for s in range(nb)
        ]
        for src in range_constexpr(nb):
            for it in range_constexpr(2):
                v = [ar8_val(vals[src][it], k) for k in range(8)]
                ss = ar8_sq(v)
                dt = ar8_dt(v, norm[it], query[it])
                if lane % 16 == 0:
                    at = ((cols[it] // 128) * nb + src) * 2
                    fx.ptr_store(ss, red + at)
                    fx.ptr_store(dt, red + at + 1)
    gpu.barrier()
    if wave == 7:
        base = (lane // 8 * 7 * nb + fx.min(lane % 8, nb - 1)) * 2
        s0 = fx.ptr_load(red + base)
        d0 = fx.ptr_load(red + base + 1)
        for k in range_constexpr(1, 7):
            s0 = s0 + fx.ptr_load(red + base + k * nb * 2)
            d0 = d0 + fx.ptr_load(red + base + k * nb * 2 + 1)
        z = ahead_logit(ahead_all(s0, lane), ahead_all(d0, lane), 1.0e-5)
        if lane < nb:
            put(ahead, t * 8 + lane + origin, z)
    gpu.barrier()


@traced
def ahead_loads(c, task):
    a, nb, tid = c["args"], c["NB"], c["tid"]
    t = tid // 32
    col = task * 128 + tid % 32 * 4
    write = c.get("ar_write", 0)
    bw = c.get("bw", fx.Int32(0))
    carry = fx.Vector.filled(2 * (nb + 3), 0, fx.Int32)
    if tid < 256:
        # The entry K2 and first K1 never read the future block. Take
        # a harmless duplicate for the final, masked slot on those seams.
        nold = nb - write
        blocks = [
            raw4(a["blocks"], t * a["blk_sm"] + src * a["blk_sr"] + col)
            for src in range(nold)
        ]
        if const_expr(write):
            src = fx.Int32(nb - 1) - bw
            blocks = blocks + [
                fx.Vector(
                    bo.buffer_load(
                        rsrc(a["blocks"]),
                        (t * a["blk_sm"] + src * a["blk_sr"] + col) // 2,
                        vec_width=2,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
            ]
        pre = raw4(a["prefix"], t * HIDDEN + col)
        nw = raw4(a["ares_nw"], col)
        qk = raw4(a["ares_qk"], col)
        carry = fx.Vector.from_elements(
            [x[k] for x in blocks + [pre, nw, qk] for k in range(2)], fx.Int32
        )
    return carry


def ahead_pair(ld, k):
    return [ld[2 * k], ld[2 * k + 1]]


def ahead_part(c, g, t):
    if c.get("ar_coalesce", False):
        got = c["poll"](
            [(c["part"], ahead_partial(k, g, t) * 2, 2) for k in range(GSL)]
        )
    else:
        got = c["poll"](
            [(c["part"], ((g * GSL + k) * 8 + t) * 2, 2) for k in range(GSL)]
        )
    ss = sum_polled(got)
    dt = f32_of(got[0][1])
    for k in range(1, 7):
        dt = dt + f32_of(got[k][1])
    return ss, dt


@traced
def ahead_local(c):
    # Wave 4 receives immutable logits. Wave 5 folds only the prefix
    # partials. Producer waves 0..3 need no gate before publishing them.
    # The 8 x 16 logit rows fit in the 2048-word reduction buffer.
    wave, lane, ns, nb = c["wave"], c["lane"], c["NS"], c["NB"]
    red, tid = c["red"], c["tid"]
    write = c.get("ar_write", 0)
    bw = c.get("bw", fx.Int32(0)) if write else 0
    live_ns = fx.Int32(nb + 1) - bw if write else ns
    # The entry MLP and first attention see NB-1 old blocks plus
    # the prefix. Their last slot is inactive. Subsequent consumers
    # also poll the appended block, published after the first K1.
    if (wave == 4) & (lane % 8 < live_ns - 1):
        early = f32_of(c["poll"]([(c["ahead"], lane, 1)])[0][0])
        fx.ptr_store(early, red + (1536 + lane // 8 * 16 + lane % 8))
    if wave == 5:
        ss, dt = ahead_part(c, lane // 8, lane % 8)
        last = ahead_logit(ahead_all(ss, lane), ahead_all(dt, lane), c["eps"])
        if lane < 8:
            fx.ptr_store(last, red + (1536 + lane * 16 + (live_ns - 1)))
    gpu.barrier()
    if tid < 128:
        t, src = tid // 16, lane % 16
        z = fx.ptr_load(red + (1536 + t * 16 + fx.min(src, live_ns - 1)))
        logit = (src < live_ns).select(z, fx.Float32(-3.0e38))
        # At most nine sources. The original 32 and 16 exchanges
        # compare with -3e38 or add zero, so these four offsets suffice.
        peak = butterfly(logit, (8, 4, 2, 1), fx.max)
        ex = (src < live_ns).select(hw_exp2(logit - peak), fx.Float32(0.0))
        den = ordered_sum(c, ex, (8, 4, 2, 1))
        if src < ns:
            fx.ptr_store(ex, red + (t * (ns + 1) + src))
        if src == 0:
            fx.ptr_store(den, red + (t * (ns + 1) + ns))


@traced
def ahead_finish(c, task, ld):
    """The same thread loads and stores its prefix word at every seam."""
    tid, nb, a = c["tid"], c["NB"], c["args"]
    coalesce = c.get("ar_coalesce", False)
    split = c.get("moment_poll", False) if coalesce else False
    snap = c.get("snapshot")
    rs = c.get("reset_rt")
    block_store = bool(
        c.get("ar_write", 0) and "bw" in c and not c.get("skip_block", False)
    )
    packed = fx.Vector.filled(2, 0, fx.Int32)
    if tid < 256:
        t, cc = tid // 32, (tid % 32) * 4
        col = task * 128 + cc
        pre = f4(ahead_pair(ld, nb))
        w = f4(ahead_pair(ld, nb + 1))
        q = f4(ahead_pair(ld, nb + 2))
        delta = [fx.ptr_load(c["delta_lds"] + (t * 128 + cc + j)) for j in range(4)]
        v = [bf16r(pre[j] + delta[j]) for j in range(4)]
        if const_expr(rs is not None):
            # K2 after the write resets to its already BF16-rounded delta.
            v = [(rs != 0).select(delta[j], v[j]) for j in range(4)]
        packed = bf4_words(v)
        bo.buffer_store(packed, rsrc(a["prefix"]), (t * HIDDEN + col) // 2)
        if const_expr(block_store):  # noqa: SIM102
            if c["bw"] != 0:
                bo.buffer_store(
                    packed,
                    rsrc(a["blocks"]),
                    (t * a["blk_sm"] + (nb - 1) * a["blk_sr"] + col) // 2,
                    cache_modifier=CM_DEV,
                )
        if const_expr(snap is not None):  # noqa: SIM102 - compile-time guard
            if snap:
                bo.buffer_store(packed, rsrc(a["delta"]), (t * HIDDEN + col) // 2)
        ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]
        dt = (
            v[0] * (w[0] * q[0])
            + v[1] * (w[1] * q[1])
            + v[2] * (w[2] * q[2])
            + v[3] * (w[3] * q[3])
        )
        ss = ordered_sum(c, ss, (16, 8, 4, 2, 1))
        dt = ordered_sum(c, dt, (16, 8, 4, 2, 1))
        if cc == 0:
            # The first 896 pairs end before the immutable ahead logits.
            at = (ahead_index(task, t) if coalesce else task * 8 + t) * 2
            if const_expr(split):
                c["put_words"](
                    c["part"], at, [ss.bitcast(fx.Int32), dt.bitcast(fx.Int32)]
                )
            else:
                c["put"](c["part"], at, ss)
                c["put"](c["part"], at + 1, dt)
    ahead_local(c)
    hold = [ahead_pair(ld, src) for src in range(nb)] + [packed]
    if const_expr(c.get("ar_write", 0) and "bw" in c):
        # During the two early seams the updated prefix is source nb-1.
        # Its inactive source nb is skipped by stage_mix to retain signed zero.
        last = [(c["bw"] != 0).select(packed[k], hold[nb - 1][k]) for k in range(2)]
        hold = hold[: nb - 1] + [last, packed]
    stage_mix(c, task, hold)


@traced
def tok_stages(c, bid, before=None):
    """Attn CTA ``bid``'s token-major AttnRes (timeline points 1 slice, 2 gate,
    3 mix, as in K2 ``tok_pts``). ``before(t, mi)`` does the CTA's work
    ahead of its slices (K2: the all-reduce of its columns -> ``delta_lds``);
    ``ar_pre``: its slices' loads issued ahead of that."""
    s, tid = c["S"], c["tid"]
    mode = c["ar_tok"]
    slots, m, m0, _ = tok_geom(s, mode)
    on, tls = c.get("on", False), c.get("tls")
    pre = c.get("ar_pre", False)
    xp = c.get("xpad", 1)  # (not inside the traced `if`)
    p_sl, p_gt, p_mx = c.get("tok_pts", (1, 2, 3))
    t = bid % slots
    mm = bid // slots
    if const_expr(mode == 4):
        live = (bid < NA) & (t < s) & (mm < m)
        if live:
            sld4 = None
            if const_expr(pre):
                sld4 = tslice_loads(c, t, mm)
            if const_expr(before is not None):
                before(t, mm)
            stage_tslice(c, t, mm, sld4)
            stamp(on, tls, tid, p_sl)
            stage_tgate(c, t)
            stamp(on, tls, tid, p_gt)
            stage_smix(c, t, mm)
            stamp(on, tls, tid, p_mx)
        if (bid < NA) & ~live:
            # an idle attn CTA's flag: x's consumers wait for all NA
            publish(c["put"], c["xrdy"], bid * xp, fx.Int32(1), tid == 0)
        return
    if bid < s:
        ld = tmix_loads(c, bid)
        if const_expr(m0 == 0):
            sld0 = None
            if const_expr(pre):
                sld0 = tslice_loads(c, bid, 0)
            if const_expr(before is not None):
                before(bid, 0)
            stage_tslice(c, bid, 0, sld0)
            stamp(on, tls, tid, p_sl)
        pw = stage_tgate(c, bid)
        stamp(on, tls, tid, p_gt)
        stage_tmix(c, bid, ld, pw)
        stamp(on, tls, tid, p_mx)
    if const_expr(m0 + m > 1):  # noqa: SIM102
        if (bid >= slots) & (bid < NA) & (t < s) & (mm < m0 + m):
            sld1 = None
            if const_expr(pre):
                sld1 = tslice_loads(c, t, mm - m0)
            if const_expr(before is not None):
                before(t, mm - m0)
            stage_tslice(c, t, mm - m0, sld1)
            stamp(on, tls, tid, p_sl)


@traced
def poll_rows_to_lds(c, region, k, n, xl, xrow, ldk, k0, t0):
    """``gemv.rows_to_lds`` from tagged pairs: columns k0 .. k0 + k of rows
    t0 .. t0 + n of the [S, ldk] bf16 rows a producer put as (word, tag) pairs
    into ``region``, polled (two pairs a spec, every thread's specs one batch)
    -> LDS rows 0 .. n - 1."""
    tid = c["tid"]
    quads = n * k // 4  # 4 bf16 = 2 pairs a spec
    per = (quads + THREADS - 1) // THREADS
    # a batch at most TAG_BATCH specs (4 registers each), stored before the next
    for b0 in range_constexpr(0, per, TAG_BATCH):
        ii = list(range(b0, min(per, b0 + TAG_BATCH)))
        es = [fx.min(tid + THREADS * i, quads - 1) for i in ii]
        tk = [(e // (k // 4), e % (k // 4) * 4) for e in es]
        got = c["poll"](
            [(region, ((t0 + t) * ldk + k0 + kk) // 2, 2) for t, kk in tk],
            batch=len(ii),
        )
        for j in range_constexpr(len(ii)):
            t, kk = tk[j]
            if tid + THREADS * ii[j] < quads:
                fx.ptr_store(
                    fx.Vector.from_elements(got[j], fx.Int32), xl + (t * xrow + kk) // 2
                )
    gpu.barrier()


@traced
def stage_gates(c, bid):
    """The gates of tokens bid, bid + 56, .. (< S) on attn CTA ``bid``."""
    s = c["S"]
    for rr in range_constexpr((s + NA - 1) // NA):
        if bid + NA * rr < s:
            stage_gate(c, bid + NA * rr)


# ---------------------------------------------------------------- gemv CTAs
def gemv_loads(c, rg, chunks):
    """This wave's weight operands of rows 16 rg .. for its K chunks ``chunks``
    (indices into wave, wave + 8, ..): a lane 64 contiguous bytes of its row a
    chunk (4 dwordx4). ``rg`` past the last group loads the last group.
    ``c["lines"]``: the same bytes as whole lines (``line_ops`` trades them)."""
    lane, wave = c["lane"], c["wave"]
    rg = fx.min(rg, GEMV_TASKS - 1)
    r_w = rsrc(c["args"]["w_in"])
    lines = c.get("lines", False)
    if lines:
        # load (h, a): rows 8 a + lane % 8, K 64 h + 32 (lane % 16 / 8) + 8 g
        row = rg * ROWS + lane % 8
        ko = (lane % ROWS) // 8 * 32 + (lane // ROWS) * 8
    else:
        row = rg * ROWS + lane % ROWS
        ko = (lane // ROWS) * 8
    out = []
    for i in chunks:
        k = (wave + WAVES * i) * KCH + ko
        if const_expr(lines):
            offs = [
                ((row + 8 * a) * HIDDEN + k + 64 * h) // 2
                for h in range(2)
                for a in range(2)
            ]
        else:
            base = (row * HIDDEN + k) // 2  # dwords
            offs = [base + 16 * q for q in range(4)]
        out.append(
            [
                fx.Vector(
                    bo.buffer_load(
                        r_w,
                        o,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_NT,
                    )
                )
                for o in offs
            ]
        )
    return out


def line_ops(ld):
    """A chunk's whole-line loads [(h, a) = (0, 0), (0, 1), (1, 0), (1, 1)] ->
    the 4 MFMA operands: q = 2 h takes row r < 8 from (h, 0) and r >= 8 from
    (h, 1) lane r - 8 (row_shr:8 into banks 2, 3); q = 2 h + 1 row r < 8 from
    (h, 0) lane r + 8 (row_shl:8 into banks 0, 1), r >= 8 from (h, 1)."""
    out = []
    for h in range(2):
        lo, hi = ld[2 * h], ld[2 * h + 1]
        q0 = [
            fx.Int32(update_dpp_i32(lo[e], hi[e], 0x118, 0xF, 0xC, False))
            for e in range(4)
        ]
        q1 = [
            fx.Int32(update_dpp_i32(hi[e], lo[e], 0x108, 0xF, 0x3, False))
            for e in range(4)
        ]
        out += [
            fx.Vector.from_elements(q0, fx.Int32),
            fx.Vector.from_elements(q1, fx.Int32),
        ]
    return out


@traced
def wait_x(c):
    """Every slice's (token-major AttnRes: every token's) x ready."""
    xp = c.get("xpad", 1)  # (not inside the traced `if`)
    if c["tid"] < tok_xflags(c["S"], c.get("ar_tok", 0)):
        c["poll"]([(c["xrdy"], c["tid"] * xp, 1)])
    gpu.barrier()


def load_x_issue(c, t0, n):
    """``load_x``'s loads (16 B a thread a round), nothing stored yet."""
    tid = c["tid"]
    words = n * HIDDEN // 8
    out = []
    for i in range((words + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, words - 1)
        out.append(
            fx.Vector(
                bo.buffer_load(
                    rsrc(c["xbuf"]),
                    (t0 * (HIDDEN // 8) + e) * 4,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
        )
    return out


@traced
def load_x(c, t0, n):
    """The bf16 x rows t0 .. t0 + n into LDS rows 0 .. (rows padded)."""
    tid = c["tid"]
    words = n * HIDDEN // 8  # 16 B chunks
    row = HIDDEN + LDS_PAD
    for i in range_constexpr((words + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, words - 1)
        v = fx.Vector(
            bo.buffer_load(
                rsrc(c["xbuf"]),
                (t0 * (HIDDEN // 8) + e) * 4,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        t = e // (HIDDEN // 8)
        k = e % (HIDDEN // 8) * 8
        if tid + THREADS * i < words:
            fx.ptr_store(v, c["xl"] + (t * row + k) // 2)
    gpu.barrier()


@traced
def load_x_store(c, t0, n, xw):
    """``load_x``'s LDS stores of the words ``load_x_issue`` loaded."""
    tid = c["tid"]
    words = n * HIDDEN // 8
    row = HIDDEN + LDS_PAD
    for i in range_constexpr(len(xw)):
        e = fx.min(tid + THREADS * i, words - 1)
        t = e // (HIDDEN // 8)
        k = e % (HIDDEN // 8) * 8
        if tid + THREADS * i < words:
            fx.ptr_store(xw[i], c["xl"] + (t * row + k) // 2)
    gpu.barrier()


@traced
def stage_gemv(c, rg, ops, t0, n, nxt=None):
    """Rows 16 rg .. of in_proj against the LDS x (tokens t0 .. t0 + n) -> bf16
    PROJ. ``nxt`` (row group, K chunks): that group's chunks issued one after
    each of this pass's first chunks' MFMAs (``g1_early``); returned."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    g = lane // ROWS
    t = fx.min(lane % ROWS, n - 1)
    row = HIDDEN + LDS_PAD
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    more = []  # type: list
    for i in range_constexpr(PER_WAVE):
        k = (wave + WAVES * i) * KCH + g * 8
        opi = line_ops(ops[i]) if const_expr(c.get("lines", False)) else ops[i]
        for q in range_constexpr(4):
            xb = fx.Vector(
                fx.ptr_load(
                    c["xl"] + (t * row + k + 32 * q) // 2,
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
            )
            acc = mfma_bf16(opi[q].bitcast(fx.BFloat16), xb.bitcast(fx.BFloat16), acc)
        if const_expr(nxt is not None and i < len(nxt[1])):
            more = more + gemv_loads(c, nxt[0], [nxt[1][i]])
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    if (tid < ROWS * n) & (rg < GEMV_TASKS):
        r = tid % ROWS
        tt = tid // ROWS
        v = bf16r(row_sum(red, r, tt))
        c["put"](c["proj"], (t0 + tt) * NPROJ + rg * ROWS + r, v)
    gpu.barrier()
    return more


# ---------------------------------------------------------------- kda
# The recurrent LDS ends before the slot vector. A slot dword per thread
# precedes five aligned int4 planes (initial state and four f_b vectors).
STATE_SLOTS = 4608
STATE_TILES = STATE_SLOTS + THREADS
STATE_END = STATE_TILES + 5 * 4 * THREADS


def _state_tile(base, stride, slot, offset):
    base = base + fx.Int64(fx.max(slot, 0)) * fx.Int64(stride) * 4
    return fx.Vector(bo.buffer_load(rsrc(base), offset, vec_width=4, dtype=T.i32))


def _fb_rows(c, h):
    # Wave w owns rows 16w..16w+15 of head h. Each lane reads 64 bytes.
    lane = c["lane"]
    row = h * HD + c["wave"] * 16 + lane % 16
    pos = row * (HD // 2) + lane // 16 * 16
    return [
        fx.Vector(
            bo.buffer_load(
                rsrc(c["args"]["w_fb"]), pos + 4 * q, vec_width=4, dtype=T.i32
            )
        )
        for q in range(4)
    ]


def state_slots(c, accepted):
    # Lanes 0..7 name destination slots. Lane 8 holds the accepted source.
    lane = c["lane"]
    index = (lane == 8).select(accepted, lane % 8)
    return ld_i32(c["args"]["st_idx"], index)


def state_panel(c, h, slots, offset):
    """Gather a single-request state panel and the wave's f_b rows."""
    a = c["args"]
    base, stride = a["rstate"], a["rs_seq"]
    rows = _fb_rows(c, h)
    state = _state_tile(base, stride, readlane(slots, 8), offset)
    return fx.Vector.from_elements(
        [slots] + [state[j] for j in range(4)] + [v[j] for v in rows for j in range(4)],
        fx.Int32,
    )


@traced
def save_state_panel(c, panel):
    if c["bid"] < NH * NVCH:
        dst, tid = c["xl"], c["tid"]
        fx.ptr_store(panel[0], dst + STATE_SLOTS + tid)
        for q in range_constexpr(5):
            tile = fx.Vector.from_elements(
                [panel[1 + q * 4 + j] for j in range_constexpr(4)], fx.Int32
            )
            fx.ptr_store(tile, dst + STATE_TILES + q * THREADS * 4 + tid * 4)


@traced
def _read_state_panel(c, h, ch):
    panel = fx.Vector.filled(21, 0, fx.Int32)
    if c["bid"] < NA:
        # These CTAs did AttnRes and never executed the input GEMV.
        accepted = uniform(ld_i32(c["args"]["num_acc"], 0)) - 1
        slots = state_slots(c, accepted)
        tid = c["tid"]
        offset = (h * HD + ch * VCH + tid // 32) * HD + tid % 32 * 4
        panel = state_panel(c, h, slots, offset)
    else:
        src, tid = c["xl"], c["tid"]
        slots = fx.ptr_load(src + STATE_SLOTS + tid)
        tiles = [
            fx.Vector(
                fx.ptr_load(
                    src + STATE_TILES + q * THREADS * 4 + tid * 4,
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
            )
            for q in range_constexpr(5)
        ]
        panel = fx.Vector.from_elements(
            [slots] + [v[j] for v in tiles for j in range_constexpr(4)], fx.Int32
        )
    return panel


# ---------------------------------------------------------------- kda_fast
# K31_KDA_FAST (``c["kda_fast"]``): the run kernel's recurrence on waves
# 0..3 only. Stock runs it on all 8 waves (two a SIMD, 32 lanes a row, 4 columns
# a lane): VALU issue bound, the older wave of a SIMD starves its partner. Here
# one wave a SIMD, 16 lanes a state row, 8 columns a lane as four packed FP32
# pairs (col, col + 64); q, k and decay are interleaved the same way in LDS and
# token j + 1's LDS reads issue ahead of token j's chain. Per element the same
# FP32 operations; the packed chain ((p0 + p1) + p2) + p3 is stock lanes l and
# l + 16's in-lane sum, their sum stock's xor-16 level, then the same row_ror 8 /
# row_ror 4 / quad_perm levels: bit-exact by construction.
def _kc_pairs(ptr):
    """Four packed (col, col + 64) pairs from 8 interleaved LDS words."""
    v4 = fx.Vector.make_type(4, fx.Float32)
    a = fx.Vector(fx.ptr_load(ptr, result_type=v4))
    b = fx.Vector(fx.ptr_load(ptr + 4, result_type=v4))
    return [
        a.shuffle(a, [0, 1]),
        a.shuffle(a, [2, 3]),
        b.shuffle(b, [0, 1]),
        b.shuffle(b, [2, 3]),
    ]


def _kc_row16(v):
    """ordered_sum's in-row levels 8, 4, 2, 1 (rotate form) on 16 lanes."""
    for ctrl in (0x128, 0x124, 0x4E, 0xB1):
        x = v.bitcast(fx.Int32)
        old = fx.Int32(llvm.mlir_poison(T.i32))
        y = fx.Int32(update_dpp_i32(old, x, ctrl, 0xF, 0xF, True))
        v = v + y.bitcast(fx.Float32)
    return v


def _kc_qk_store(c, row, lane, a, b):
    """The l2norm lane's columns lane and lane + 64 as one interleaved pair."""
    fx.ptr_store(
        fx.Vector.from_elements([a, b], fx.Float32),
        c["qkl"] + (row * HD + lane // 4 * 8 + lane % 4 * 2),
    )


def _kc_decay_at(t, wave, lane, i):
    """The kc LDS word of decay (t, kk), kk = 16 wave + 4 (lane / 16) + i."""
    return t * HD + (wave % 4 * 4 + lane // 16) * 8 + 2 * i + wave // 4


def _kc_panel_global(c, h, slots, offset):
    """state_panel at kc's offset plus the hi tile (offset + 64): 25 words."""
    a = c["args"]
    p = state_panel(c, h, slots, offset)
    hi = _state_tile(a["rstate"], a["rs_seq"], readlane(slots, 8), offset + 64)
    return fx.Vector.from_elements(
        [p[j] for j in range(21)] + [hi[j] for j in range(4)], fx.Int32
    )


def _kc_panel_lds(src, tid):
    """The LDS panel with kc's state words (stock threads 32 r + i, + 16)."""
    v4 = fx.Vector.make_type(4, fx.Int32)
    slots = fx.ptr_load(src + STATE_SLOTS + tid)
    t = tid // 16 % 16 * 32 + tid % 16
    lo = fx.Vector(fx.ptr_load(src + STATE_TILES + t * 4, result_type=v4))
    fb = [
        fx.Vector(
            fx.ptr_load(src + STATE_TILES + q * THREADS * 4 + tid * 4, result_type=v4)
        )
        for q in range(1, 5)
    ]
    hi = fx.Vector(fx.ptr_load(src + STATE_TILES + t * 4 + 64, result_type=v4))
    return fx.Vector.from_elements(
        [slots]
        + [lo[j] for j in range(4)]
        + [v[j] for v in fb for j in range(4)]
        + [hi[j] for j in range(4)],
        fx.Int32,
    )


@traced
def _kc_read_state_panel(c, h, ch):
    """_read_state_panel in kc's thread layout (row tid / 16 % 16, columns
    4 (tid % 16) .. and + 64): [slots, state lo, f_b rows, state hi] (25 words),
    with stock's single bid < NA branch."""
    panel = fx.Vector.filled(25, 0, fx.Int32)
    if c["bid"] < NA:
        accepted = uniform(ld_i32(c["args"]["num_acc"], 0)) - 1
        slots = state_slots(c, accepted)
        tid = c["tid"]
        offset = (h * HD + ch * VCH + tid // 16 % 16) * HD + tid % 16 * 4
        panel = _kc_panel_global(c, h, slots, offset)
    else:
        src, tid = c["xl"], c["tid"]
        panel = _kc_panel_lds(src, tid)
    return panel


@traced
def _kc_loop(c, k, r, live0):
    """kc_recur's loop on one wave: 4 rows, 16 lanes a row."""
    L, tid = c["L"], c["tid"]
    base = tid % 16 * 8
    zero = fx.Float32(0.0)
    st = k["st8"].bitcast(fx.Float32)
    p = [
        fx.Vector.from_elements(
            [live0.select(st[e], zero), live0.select(st[4 + e], zero)], fx.Float32
        )
        for e in range(4)
    ]
    outs = []
    flat = []

    def loads(j):
        # (decay, k, q pairs, v, beta) of token j
        return (
            _kc_pairs(c["decay"] + (j * HD + base)),
            _kc_pairs(c["qkl"] + ((2 * j + 1) * HD + base)),
            _kc_pairs(c["qkl"] + (2 * j * HD + base)),
            fx.ptr_load(c["vloc"] + (j * VCH + r)),
            fx.ptr_load(c["beta"] + j),
        )

    nxt = loads(0)
    for j in range_constexpr(L):
        # token j + 1's LDS reads issued ahead of token j's chain
        cur = nxt
        if const_expr(j + 1 < L):
            nxt = loads(j + 1)
        d, kv, qv, vj, bj = cur
        p = [p[e] * d[e] for e in range(4)]
        t = [p[e] * kv[e] for e in range(4)]
        a = t[0] + t[1]
        a = a + t[2]
        a = a + t[3]
        u = _kc_row16(a[0] + a[1])
        vn = (vj - u) * bj
        p = [p[e] + kv[e] * vn for e in range(4)]
        o = [p[e] * qv[e] for e in range(4)]
        b = o[0] + o[1]
        b = b + o[2]
        b = b + o[3]
        outs.append(live0.select(bf16r(_kc_row16(b[0] + b[1])), zero))
        flat += [p[e][0] for e in range(4)] + [p[e][1] for e in range(4)]
    if tid % 16 == 0:
        for j in range_constexpr(L):
            fx.ptr_store(outs[j], c["ol"] + (j * VCH + r))
    return fx.Vector.from_elements(flat, fx.Float32)


@traced
def kc_recur(c, k, req, h, ch):
    """``kda_recur`` with 16 lanes a state row on waves 0..3 (one wave a
    SIMD); a lane keeps columns 4 i .. and 4 i + 64 .. as four packed pairs.
    Same FP32 operations, in-lane sums and reduction tree as kda_recur."""
    L, tid = c["L"], c["tid"]
    assert L == 8 and c["st_defer"] and not c["ring"] and c.get("prestate", False)
    live0 = k["slot0"] > 0
    r = tid // 16 % 16
    # No zero fill for waves 4..7: they never read it.
    pend = fx.Vector(llvm.mlir_poison(fx.Vector.make_type(8 * L, fx.Float32)))
    if uniform(c["wave"]) < 4:
        pend = _kc_loop(c, k, r, live0)
    k["pend16"] = pend
    gpu.barrier()
    if tid < L:
        ss = fx.Float32(0.0)
        for e in range_constexpr(VCH):
            x = fx.ptr_load(c["ol"] + (tid * VCH + e))
            ss = ss + x * x
        c["put"](c["onrm"], ((req * NH + h) * L + tid) * NVCH + ch, ss)
    gpu.barrier()


@traced
def _kc_flush_masked(c, k, pend, off, live0, tid):
    """kc_flush's stores, tid < 256 folded into each token's condition (one
    branch a token, as stock)."""
    a = c["args"]
    for j in range_constexpr(c["L"]):
        slot = k["slots"][j]
        if (slot > 0) & live0 & (tid < 256):
            dst = rsrc(a["rstate"] + fx.Int64(slot) * fx.Int64(a["rs_seq"]) * 4)
            lo = fx.Vector.from_elements(
                [pend[8 * j + e] for e in range(4)], fx.Float32
            )
            hi = fx.Vector.from_elements(
                [pend[8 * j + 4 + e] for e in range(4)], fx.Float32
            )
            bo.buffer_store(lo, dst, off, cache_modifier=c["st_cm"])
            bo.buffer_store(hi, dst, off + 64, cache_modifier=c["st_cm"])


@traced
def kc_flush(c, k, h, ch):
    """``kda_state_flush`` for kc_recur: waves 0..3, two 16-byte stores a token."""
    tid = c["tid"]
    live0 = k["slot0"] > 0
    pend = k["pend16"]
    off = (h * HD + ch * VCH + tid // 16 % 16) * HD + tid % 16 * 4
    _kc_flush_masked(c, k, pend, off, live0, tid)


def kda_stage(c, req, h, ch):
    """The task's inputs that need no hand-off, issued before its first poll:
    metadata, the owned channels' conv window / weights, the initial state rows,
    the f_b rows of this wave and the per-head constants."""
    L, sl, tid, lane, wave = c["L"], c["SL"], c["tid"], c["lane"], c["wave"]
    a = c["args"]
    k = {}
    # every value a buffer resource is built on wave-uniform (else a waterfall)
    prestate = c.get("prestate", False)
    if prestate:
        assert L == 8 and c["reorder"] and not c["ring"]
        if const_expr(c.get("kda_fast", False)):
            panel = _kc_read_state_panel(c, h, ch)
        else:
            panel = _read_state_panel(c, h, ch)
        k["slot0"] = readlane(panel[0], 8)
        k["slots"] = [readlane(panel[0], j) for j in range(L)]
    else:
        k["slot_c"] = uniform(ld_i32(a["st_idx"], req * a["st_stride"]))
        if c["ring"]:
            # the committed state and conv window are canonical: one slot, offset 0
            k["acc_idx"] = 0
            k["slot0"] = k["slot_c"]
            k["slots"] = []
        else:
            k["acc_idx"] = uniform(ld_i32(a["num_acc"], req)) - 1
            k["slot0"] = uniform(
                ld_i32(a["st_idx"], req * a["st_stride"] + k["acc_idx"])
            )
            k["slots"] = [
                uniform(ld_i32(a["st_idx"], req * a["st_stride"] + j)) for j in range(L)
            ]
    if not c.get("reorder", False):
        # conv: thread < 48 owns channel (part, d)
        ct = fx.min(lane if c.get("kfast", 0) & 2 else tid, 3 * VCH - 1)
        part = ct // VCH
        chan = part * PROJ + h * HD + ch * VCH + ct % VCH
        cs = a["conv_st"] + fx.Int64(fx.max(k["slot_c"], 0)) * fx.Int64(a["cs_seq"]) * 2
        co = chan * a["cs_dim"]  # the channel's first entry (bf16 elements)
        k["cs"], k["co"], k["chan"], k["part"] = cs, co, chan, part
        k["cw"] = fx.Vector(
            bo.buffer_load(rsrc(a["conv_w"]), chan * CONV_W, vec_width=4, dtype=T.f32)
        )
        k["win"] = [
            ld_bf(cs, co + (k["acc_idx"] + j) * a["cs_tok"]) for j in range(CONV_W - 1)
        ]
        k["old"] = [
            ld_bf(cs, co + (k["acc_idx"] + 1 + j) * a["cs_tok"]) for j in range(sl - L)
        ]
    # recurrence: thread -> state row v = tid / 32, k columns (tid % 32) 4 ..
    vr = ch * VCH + tid // 32
    k0 = (tid % 32) * 4
    k["head_off"] = (h * HD + vr) * HD + k0
    if prestate:
        tiles = [
            fx.Vector.from_elements([panel[1 + 4 * q + j] for j in range(4)], fx.Int32)
            for q in range(5)
        ]
        k["st"] = tiles[0].bitcast(fx.Float32)
        k["fb"] = tiles[1:]
        if const_expr(c.get("kda_fast", False)):
            # kc's lo / hi state words (``_kc_read_state_panel``)
            k["st8"] = fx.Vector.from_elements(
                [panel[1 + j] for j in range(4)] + [panel[21 + j] for j in range(4)],
                fx.Int32,
            )
    else:
        k["st"] = _state_tile(
            a["rstate"], a["rs_seq"], k["slot0"], k["head_off"]
        ).bitcast(fx.Float32)
        k["fb"] = _fb_rows(c, h)
    k["aa"] = hw_exp2(ld_f32(a["a_log"], h) * fx.Float32(LOG2E))
    k["dtb"] = [
        ld_f32(a["dt_bias"], h * HD + wave * 16 + 4 * (lane // 16) + i)
        for i in range(4)
    ]
    return k


@traced
def kda_conv(c, k, req, h, ch):
    """Owned channels: the spec conv update of request ``req``'s L tokens -> new
    conv state; q / k out through QK, v to LDS."""
    L, sl, tid = c["L"], c["SL"], c["tid"]
    a = c["args"]
    stamp(c["on"], c["tls"], tid, 12)
    if tid < 3 * VCH:
        xs = c["poll"](
            [(c["proj"], (req * L + j) * NPROJ + k["chan"], 1) for j in range(L)]
        )
        xv = [f32_of(xs[j][0]) for j in range(L)]
        stamp(c["on"], c["tls"], tid, 13)
        rs = rsrc(k["cs"])
        if k["slot_c"] > 0:
            for j in range_constexpr(sl):
                nv = k["old"][j] if j < sl - L else xv[j - (sl - L)]
                bo.buffer_store(
                    fx.Float32(nv).to(fx.BFloat16), rs, k["co"] + j * a["cs_tok"]
                )
        stamp(c["on"], c["tls"], tid, 14)
        seq = k["win"] + xv
        for j in range_constexpr(L):
            acc = fx.Float32(0.0)
            for q in range_constexpr(CONV_W):
                acc = acc + k["cw"][q] * seq[j + q]
            o = bf16r(acc * sigmoid_c(c, acc))
            if k["part"] < 2:
                c["put"](
                    c["qk"],
                    ((req * NH + h) * L + j) * 2 * HD
                    + k["part"] * HD
                    + ch * VCH
                    + tid % VCH,
                    o,
                )
            if k["part"] == 2:
                fx.ptr_store(o, c["vloc"] + (j * VCH + tid % VCH))
                if const_expr(c["ring"]):
                    bo.buffer_store(
                        fx.Float32(o).to(fx.BFloat16),
                        rsrc(a["ring_v"]),
                        ((req * NH + h) * L + j) * HD + ch * VCH + tid % VCH,
                    )
    gpu.barrier()


@traced
def kda_conv_rows(c, k, req, h, ch):
    """One wave per verify position, 48 lanes for Q/K/V, using FA as a
    temporary 11x64 scratchpad before kda_gates. The reads of the previous
    convolution state must precede any overwrites of this channel."""
    lane, j = c["lane"], c["wave"]
    a = c["args"]
    if lane < 3 * VCH:
        at = (req * 8 + j) * NPROJ + k["chan"]
        x = f32_of(c["poll"]([(c["proj"], at, 1)])[0][0])
        fx.ptr_store(x, c["fa"] + ((j + 3) * 64 + lane))
        if j == 0:
            for i in range_constexpr(3):
                fx.ptr_store(k["win"][i], c["fa"] + (64 * i + lane))
    gpu.barrier()
    if lane < 3 * VCH:
        seq = [fx.ptr_load(c["fa"] + ((j + i) * 64 + lane)) for i in range(4)]
        if k["slot_c"] > 0:
            rs = rsrc(k["cs"])
            if j == 0:
                for i in range_constexpr(2):
                    bo.buffer_store(
                        seq[i + 1].to(fx.BFloat16), rs, k["co"] + i * a["cs_tok"]
                    )
            bo.buffer_store(seq[3].to(fx.BFloat16), rs, k["co"] + (j + 2) * a["cs_tok"])
        acc = fx.Float32(0.0)
        for i in range_constexpr(4):
            acc = acc + k["cw"][i] * seq[i]
        o = bf16r(acc * sigmoid_c(c, acc))
        if k["part"] < 2:
            c["put"](
                c["qk"],
                ((req * NH + h) * 8 + j) * 2 * HD
                + k["part"] * HD
                + ch * VCH
                + lane % VCH,
                o,
            )
        if k["part"] == 2:
            fx.ptr_store(o, c["vloc"] + (j * VCH + lane % VCH))
    gpu.barrier()


def _decay_bound(c):
    if c.get("k1_relay", 0):
        # Rematerialize the exact FP32 constant at use to avoid a VGPR
        # spill across the longer K1 issue window on gfx950.
        assert c["lb"] == -5.0
        return fx.Float32(
            llvm.inline_asm(
                T.f32, [], "v_mov_b32 $0, 0xc0a00000", "=v", has_side_effects=True
            )
        )
    return fx.Float32(c["lb"])


@traced
def _projected_decay(c, k, wave, lane):
    """Wait for all FA rows in LDS before reading across tokens."""
    kc = c.get("kda_fast", False)
    gpu.barrier()
    t = lane % 8
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for qstep in range_constexpr(4):
        kb = (lane // 16) * 16 + 4 * qstep
        xb = fx.Vector(
            fx.ptr_load(
                c["fa"] + (t * 68 + kb), result_type=fx.Vector.make_type(4, fx.Float32)
            )
        ).bitcast(fx.BFloat16)
        acc = mfma_bf16(k["fb"][qstep].bitcast(fx.BFloat16), xb, acc)
    if lane % 16 < 8:
        for i in range_constexpr(4):
            kk = wave * 16 + 4 * (lane // 16) + i
            g = bf16r(acc[i]) + k["dtb"][i]
            gate = _decay_bound(c) * sigmoid_c(c, k["aa"] * g)
            if const_expr(kc):
                fx.ptr_store(
                    hw_exp2(gate * fx.Float32(LOG2E)),
                    c["decay"] + _kc_decay_at(t, wave, lane, i),
                )
            else:
                fx.ptr_store(
                    hw_exp2(gate * fx.Float32(LOG2E)), c["decay"] + (t * HD + kk)
                )


@traced
def projected_gates(c, k, h, ch):
    """Read Q/K, V, FA and gates. The native overlap path requests FA first."""
    wave, lane = c["wave"], c["lane"]
    base = wave * NPROJ
    q = base + h * HD + lane
    at = c["proj"]
    specs = [
        (at, base + FA_0 + 2 * lane, 2),
        (at, q, 1),
        (at, q + 64, 1),
        (at, q + PROJ, 1),
        (at, q + PROJ + 64, 1),
        (at, base + BETA_0 + h, 1),
        (at, base + 2 * PROJ + h * HD + ch * VCH + lane % VCH, 1),
    ]
    early_gate = c.get("gate_norm", False)
    if const_expr(early_gate):
        # This extra read follows the *output* lane assignment. Only
        # the first two waves consume it. Keep other waves in bounds.
        j = c["tid"] // VCH % 8
        vr = ch * VCH + lane % VCH
        specs = specs + [(at, j * NPROJ + G2_0 + h * HD + vr, 1)]
    overlap = c.get("kda_overlap", 0)
    kc = c.get("kda_fast", False)
    if const_expr(overlap):
        got = c["poll"](specs[:1])
        # Keep the remaining seven tagged reads outstanding across the
        # four decay MFMAs. Validation retries only stale packets.
        rocdl.sched_barrier(0)
        pending = c["poll"](specs[1:], issue=True)
        rocdl.sched_barrier(0)
    else:
        got = c["poll"](specs)
        if const_expr(early_gate):
            k["out_gate"] = sigmoid_c(c, f32_of(got[7][0]))
    # Each wave owns one token. Pack two BF16 values per LDS word and pad
    # the 64-word row for the subsequent cross-token MFMA reads.
    fa = fx.Vector.from_elements([f32_of(w) for w in got[0]], fx.Float32)
    fx.ptr_store(
        fa.to(fx.BFloat16).bitcast(fx.Float32)[0], c["fa"] + (wave * 68 + lane)
    )
    if const_expr(overlap):
        _projected_decay(c, k, wave, lane)
        rocdl.sched_barrier(0)
        got = got + c["poll"](specs[1:], initial=pending)
        if const_expr(early_gate):
            k["out_gate"] = sigmoid_c(c, f32_of(got[7][0]))
    if lane == 0:
        fx.ptr_store(sigmoid_c(c, f32_of(got[5][0])), c["beta"] + wave)
    if lane < VCH:
        fx.ptr_store(f32_of(got[6][0]), c["vloc"] + (wave * VCH + lane))
    for i in range_constexpr(2):
        row = wave * 2 + i
        x0 = f32_of(got[1 + 2 * i][0])
        x1 = f32_of(got[2 + 2 * i][0])
        ss = ordered_sum(c, x0 * x0 + x1 * x1, (32, 16, 8, 4, 2, 1))
        sc = hw_rsq(ss + fx.Float32(1e-6))
        if const_expr(i == 0):
            sc = sc * fx.Float32(HD**-0.5)
        if const_expr(kc):
            _kc_qk_store(c, row, lane, x0 * sc, x1 * sc)
        else:
            fx.ptr_store(x0 * sc, c["qkl"] + (row * HD + lane))
            fx.ptr_store(x1 * sc, c["qkl"] + (row * HD + 64 + lane))
    if const_expr(not overlap):
        _projected_decay(c, k, wave, lane)
    gpu.barrier()


@traced
def kda_gates(c, k, req, h):
    """f_a, beta and the head's q / k (one poll batch a thread); g1 = f_b f_a by
    MFMA (a wave 16 rows) -> lower-bound gate -> decay in LDS; q / k l2-normed
    (q scaled)."""
    L, tid, lane, wave = c["L"], c["tid"], c["lane"], c["wave"]

    if const_expr(c.get("kfast", 0) & 1):
        # For eight tokens all input lengths are exact multiples of the CTA
        # width. Only fetch words this thread actually uses, in one poll.
        fa_base = (req * L + tid // HD) * NPROJ + FA_0 + tid % HD
        qk_base = (req * NH + h) * L * 2 * HD + tid
        got = c["poll"](
            [(c["proj"], fa_base + i * 4 * NPROJ, 1) for i in range(2)]
            + [(c["qk"], qk_base + i * THREADS, 1) for i in range(4)]
        )
        for i in range_constexpr(2):
            fx.ptr_store(f32_of(got[i][0]), c["fa"] + (tid + i * THREADS))
        for i in range_constexpr(4):
            fx.ptr_store(f32_of(got[2 + i][0]), c["qkl"] + (tid + i * THREADS))
    else:
        n_fa = L * HD
        n = n_fa + L * 2 * HD
        per = (n + THREADS - 1) // THREADS
        specs = []
        for i in range_constexpr(per):
            e = fx.min(tid + THREADS * i, n - 1)
            fa_at = (req * L + e // HD) * NPROJ + FA_0 + e % HD
            qk_at = (req * NH + h) * L * 2 * HD + (e - n_fa)
            specs.append((e, fa_at, qk_at))
        # two regions, two batches: the f_a pairs, then the q / k pairs
        got_fa = c["poll"](
            [
                (c["proj"], fx.min(fa, (req * L + L) * NPROJ - 1), 1)
                for _, fa, _ in specs
            ]
        )
        got_qk = c["poll"](
            [
                (c["qk"], fx.max(qk, (req * NH + h) * L * 2 * HD), 1)
                for _, _, qk in specs
            ]
        )
        for i in range_constexpr(per):
            e = specs[i][0]
            if tid + THREADS * i < n_fa:
                fx.ptr_store(f32_of(got_fa[i][0]), c["fa"] + e)
            if (tid + THREADS * i >= n_fa) & (tid + THREADS * i < n):
                fx.ptr_store(f32_of(got_qk[i][0]), c["qkl"] + (e - n_fa))
    if tid < L:
        b = c["poll"]([(c["proj"], (req * L + tid) * NPROJ + BETA_0 + h, 1)])[0][0]
        fx.ptr_store(sigmoid_c(c, f32_of(b)), c["beta"] + tid)
    gpu.barrier()
    # g1 rows 16 wave .. x tokens: A = f_b rows (staged), B = f_a [token][K]
    t = fx.min(lane % 16, L - 1)
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for q in range_constexpr(4):
        kb = (lane // 16) * 32 + 8 * q
        xs = [fx.ptr_load(c["fa"] + (t * HD + kb + e)) for e in range(8)]
        xb = fx.Vector.from_elements(xs, fx.Float32).to(fx.BFloat16)
        acc = mfma_bf16(k["fb"][q].bitcast(fx.BFloat16), xb, acc)
    for i in range_constexpr(4):
        kk = wave * 16 + 4 * (lane // 16) + i
        g = bf16r(acc[i]) + k["dtb"][i]
        gate = fx.Float32(c["lb"]) * sigmoid_c(c, k["aa"] * g)
        if lane % 16 < L:
            fx.ptr_store(hw_exp2(gate * fx.Float32(LOG2E)), c["decay"] + (t * HD + kk))
    # l2norm: q / k row r (2 L rows of 128) on wave r % 8
    for rr in range_constexpr((2 * L + WAVES - 1) // WAVES):
        row = fx.min(wave + WAVES * rr, 2 * L - 1)
        x0 = fx.ptr_load(c["qkl"] + (row * HD + lane))
        x1 = fx.ptr_load(c["qkl"] + (row * HD + 64 + lane))
        ss = butterfly(x0 * x0 + x1 * x1, (32, 16, 8, 4, 2, 1))
        sc = hw_rsq(ss + fx.Float32(1e-6))
        sc = (row % 2 == 0).select(sc * fx.Float32(HD**-0.5), sc)
        if wave + WAVES * rr < 2 * L:
            fx.ptr_store(x0 * sc, c["qkl"] + (row * HD + lane))
            fx.ptr_store(x1 * sc, c["qkl"] + (row * HD + 64 + lane))
    gpu.barrier()


@traced
def kda_ring(c, req, h, ch):
    """ReplaySSM: the head's normalized k, decay and beta (LDS, as the recurrence
    reads them) -> the ring, by the head's first task."""
    L, tid = c["L"], c["tid"]
    a = c["args"]
    n = L * HD // 4  # 4 columns a thread
    if ch == 0:
        for i in range_constexpr((n + THREADS - 1) // THREADS):
            e = fx.min(tid + THREADS * i, n - 1)
            j = e // (HD // 4)
            kk = e % (HD // 4) * 4
            kv = [fx.ptr_load(c["qkl"] + ((2 * j + 1) * HD + kk + x)) for x in range(4)]
            dv = [fx.ptr_load(c["decay"] + (j * HD + kk + x)) for x in range(4)]
            at = ((req * NH + h) * L + j) * 2 * HD + kk
            if tid + THREADS * i < n:
                bo.buffer_store(
                    fx.Vector.from_elements(kv, fx.Float32), rsrc(a["ring_kd"]), at
                )
                bo.buffer_store(
                    fx.Vector.from_elements(dv, fx.Float32),
                    rsrc(a["ring_kd"]),
                    at + HD,
                )
        if tid < L:
            bo.buffer_store(
                fx.ptr_load(c["beta"] + tid),
                rsrc(a["ring_beta"]),
                (req * NH + h) * L + tid,
            )


@traced
def kda_recur(c, k, req, h, ch):
    """State rows 16 ch .. of head h: the recurrence over the L tokens, a state
    written a token, bf16 outputs to LDS ``ol`` and their partial norms (ONRM)."""
    L, tid, lane = c["L"], c["tid"], c["lane"]
    a = c["args"]
    v = tid // 32
    k0 = (tid % 32) * 4
    live0 = k["slot0"] > 0
    # The eight output dots are independent once the state for their
    # token is available. Keep their lane partials live across the
    # recurrence and issue one lane exchange per dot at each level.
    # The state correction p still needs all five levels immediately.
    batch_out = c.get("group_heads", False)
    dots = []
    stv = [live0.select(k["st"][e], fx.Float32(0.0)) for e in range(4)]
    for j in range_constexpr(L):
        qv = [fx.ptr_load(c["qkl"] + ((2 * j) * HD + k0 + e)) for e in range(4)]
        kv = [fx.ptr_load(c["qkl"] + ((2 * j + 1) * HD + k0 + e)) for e in range(4)]
        dk = [fx.ptr_load(c["decay"] + (j * HD + k0 + e)) for e in range(4)]
        stv = [stv[e] * dk[e] for e in range(4)]
        p = stv[0] * kv[0] + stv[1] * kv[1] + stv[2] * kv[2] + stv[3] * kv[3]
        p = ordered_sum(c, p, (16, 8, 4, 2, 1))
        vn = (fx.ptr_load(c["vloc"] + (j * VCH + v)) - p) * fx.ptr_load(c["beta"] + j)
        stv = [stv[e] + vn * kv[e] for e in range(4)]
        o = stv[0] * qv[0] + stv[1] * qv[1] + stv[2] * qv[2] + stv[3] * qv[3]
        if const_expr(batch_out):
            dots.append(o)
        else:
            o = bf16r(ordered_sum(c, o, (16, 8, 4, 2, 1)))
            o = live0.select(o, fx.Float32(0.0))
        if const_expr(not c["ring"]):
            if const_expr(c.get("st_defer", False)):
                # (the run kernel) the token's state kept: ``kda_state_flush``
                k.setdefault("pend", []).append((j, list(stv)))
            else:
                slot = k["slots"][j]
                if (slot > 0) & live0:
                    dst = rsrc(a["rstate"] + fx.Int64(slot) * fx.Int64(a["rs_seq"]) * 4)
                    bo.buffer_store(
                        fx.Vector.from_elements(stv, fx.Float32),
                        dst,
                        k["head_off"],
                        cache_modifier=c["st_cm"],
                    )
        if const_expr(not batch_out):  # noqa: SIM102 - compile-time guard
            if lane % 32 == 0:
                fx.ptr_store(o, c["ol"] + (j * VCH + v))
    if const_expr(batch_out):
        for off in (16, 8, 4, 2, 1):
            dots = [butterfly(dot, (off,)) for dot in dots]
        outs = [live0.select(bf16r(dot), fx.Float32(0.0)) for dot in dots]
        if lane % 32 == 0:
            for j in range_constexpr(L):
                fx.ptr_store(outs[j], c["ol"] + (j * VCH + v))
    gpu.barrier()
    if tid < L:
        ss = fx.Float32(0.0)
        for e in range_constexpr(VCH):
            x = fx.ptr_load(c["ol"] + (tid * VCH + e))
            ss = ss + x * x
        c["put"](c["onrm"], ((req * NH + h) * L + tid) * NVCH + ch, ss)
    gpu.barrier()


@traced
def kda_state_flush(c, k):
    """``kda_recur``'s state stores, held back (``st_defer``) behind the task's
    outputs: a wave's stores retire in order, so the task's ONRM put (and the
    norm's poll behind it) otherwise waits for the 8 state stores in front."""
    a = c["args"]
    live0 = k["slot0"] > 0
    for j, stv in k.get("pend", []):
        slot = k["slots"][j]
        if (slot > 0) & live0:
            dst = rsrc(a["rstate"] + fx.Int64(slot) * fx.Int64(a["rs_seq"]) * 4)
            bo.buffer_store(
                fx.Vector.from_elements(stv, fx.Float32),
                dst,
                k["head_off"],
                cache_modifier=c["st_cm"],
            )


@traced
def kda_norm(c, req, h, ch):
    """Rows 16 ch ..: gated RMSNorm over the head's 128 (every chunk's partial)
    -> core_out."""
    L, tid = c["L"], c["tid"]
    a = c["args"]
    if tid < L * VCH:
        j = tid // VCH
        e = tid % VCH
        vr = ch * VCH + e
        got = c["poll"](
            [(c["onrm"], ((req * NH + h) * L + j) * NVCH + q, 1) for q in range(NVCH)]
            + [(c["proj"], (req * L + j) * NPROJ + G2_0 + h * HD + vr, 1)]
        )
        ss = sum_polled(got[:NVCH])
        r = hw_rsq(ss * fx.Float32(1.0 / HD) + fx.Float32(c["onorm_eps"]))
        y = (
            fx.ptr_load(c["ol"] + (j * VCH + e))
            * r
            * ld_bf(a["on_w"], vr)
            * sigmoid_c(c, f32_of(got[NVCH][0]))
        )
        bo.buffer_store(
            y.to(fx.BFloat16), rsrc(a["core_out"]), (req * L + j) * PROJ + h * HD + vr
        )
    gpu.barrier()


@traced
def kda_tasks(c, on, tls):
    s, L, tid, bid = c["S"], c["L"], c["tid"], c["bid"]
    for task in range(first_task(bid, c["kda0"]), (s // L) * NH * NVCH, BLOCKS):
        req = task // (NH * NVCH)
        h = (task // NVCH) % NH
        ch = task % NVCH
        k = kda_stage(c, req, h, ch)
        stamp(on, tls, tid, 7)
        kda_conv(c, k, req, h, ch)
        stamp(on, tls, tid, 8)
        kda_gates(c, k, req, h)
        if const_expr(c["ring"]):
            kda_ring(c, req, h, ch)
        stamp(on, tls, tid, 9)
        kda_recur(c, k, req, h, ch)
        stamp(on, tls, tid, 10)
        kda_norm(c, req, h, ch)
        stamp(on, tls, tid, 11)


# ---------------------------------------------------------------- kernel
_BUILDS: dict = {}


def build(key: KdaPreBuild):
    if key in _BUILDS:
        return _BUILDS[key]
    s, L = key.tokens, key.qlen
    ns = key.nblocks + 1
    lay = scratch_layout(key)
    xrow = HIDDEN + LDS_PAD
    assert 1 <= s <= MAX_S and L <= 16 and key.nblocks >= 0
    if key.nblocks == 0:
        # The dense first layer receives the unmodified embedding rows.
        assert not key.delta and key.write_idx == 0 and s == L == 8
    assert key.inproj >= 0 and key.inproj + key.x_ahead <= PER_WAVE
    # the mix re-reads blocks 0 .. nblocks - 1: none may be this launch's write
    assert vals_all(s, ns) or key.write_idx < 0 or key.write_idx >= key.nblocks
    ar_tok = key.ar_tok if tok_on(s, key.ar_tok) and s <= K1_TOK_ROWS else 0
    if key.nblocks == 0:
        ar_tok = 3  # token-owned prefix and one XRDY flag per token
    assert not ar_tok or key.write_idx < 0 or key.write_idx >= key.nblocks
    tok_words = tok_lds_words(s, ns, ar_tok)

    @fx.struct
    class AttnLds:
        vals: fx.Array[
            fx.Float32, max(vals_words(s, ns), tok_vals_words(s, ns, ar_tok)), 16
        ]

    @fx.struct
    class TokLds:
        part: fx.Array[fx.Float32, max(tok_words - HIDDEN, 1), 16]
        prow: fx.Array[fx.Float32, HIDDEN if tok_words > HIDDEN else 1, 16]

    @fx.struct
    class GemvLds:
        xl: fx.Array[fx.Int32, min(s, XT) * xrow // 2, 16]

    @fx.struct
    class KdaLds:
        fa: fx.Array[fx.Float32, L * HD, 16]
        qkl: fx.Array[fx.Float32, L * 2 * HD, 16]
        decay: fx.Array[fx.Float32, L * HD, 16]
        vloc: fx.Array[fx.Float32, L * VCH, 16]
        ol: fx.Array[fx.Float32, L * VCH, 16]
        beta: fx.Array[fx.Float32, 16, 16]

    @fx.union
    class RoleLds:
        attn: AttnLds
        tok: TokLds
        gemv: GemvLds
        kda: KdaLds

    @fx.struct
    class Smem:
        red: fx.Array[fx.Float32, WAVES * 64 * 4, 16]
        tls: fx.Array[fx.Int64, TL_POINTS, 16]

    keyed = key_tuple(key, _SOURCES)
    name = (
        f"k3_mono_kda_pre_s{s}_l{L}_nb{key.nblocks}_d{int(key.delta)}"
        f"_t{int(key.timeline)}"
        + ("_ns" if key.stream_states else "")
        + f"_ip{key.inproj}"
        + ("_ln" if key.lines else "")
        + ("_xp" if key.xrdy_at else "")
        + ("_ring" if key.ring else "")
        + (f"_at{ar_tok}" if ar_tok else "")
        + ("_ap" if key.ar_pre else "")
        + (f"_xa{key.x_ahead}" if key.x_ahead else "")
        + (f"_ge{key.g1_early}" if key.g1_early else "")
    )

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kda_pre(
        prefix: Int64,
        delta: Int64,
        blocks: Int64,
        blk_sm: Int32,
        blk_sr: Int32,
        ares_nw: Int64,
        ares_qk: Int64,
        in_nw: Int64,
        w_in: Int64,
        w_fb: Int64,
        conv_w: Int64,
        conv_st: Int64,
        cs_seq: Int32,
        cs_dim: Int32,
        cs_tok: Int32,
        a_log: Int64,
        dt_bias: Int64,
        on_w: Int64,
        rstate: Int64,
        rs_seq: Int32,
        st_idx: Int64,
        st_stride: Int32,
        num_acc: Int64,
        ring_kd: Int64,
        ring_v: Int64,
        ring_beta: Int64,
        core_out: Int64,
        scratch: Int64,
        layer: Int32,
        epoch: Int64,
        health: Int64,
        alarm: Int64,
        tl: Int64,
    ):
        _ = keyed
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        alloc = fx.SharedAllocator()
        lds = alloc.allocate(Smem).peek()
        role = alloc.allocate(RoleLds)
        al, gl, kl = role.attn.peek(), role.gemv.peek(), role.kda.peek()
        tk = role.tok.peek()
        mb = Mailbox(
            step_tag(epoch, layer) - 1,
            health,
            alarm,
            region_ids(REGIONS + TOK_REGIONS),
        )
        c = {
            "S": s,
            "L": L,
            "NS": ns,
            "NB": key.nblocks,
            "SL": key.state_len,
            "tid": tid,
            "bid": bid,
            "lane": tid % 64,
            "wave": tid // 64,
            "delta": key.delta,
            "eps": key.eps,
            "out_eps": key.out_eps,
            "onorm_eps": key.onorm_eps,
            "lb": key.lower_bound,
            "kda0": key.kda0,
            "write_idx": key.write_idx,
            "st_cm": (CM_NT | CM_DEV) if key.stream_states else 0,
            "ring": key.ring,
            "vals_all": vals_all(s, ns),
            "lines": key.lines,
            "ar_tok": ar_tok,
            "ar_pre": key.ar_pre,
            "xpad": 8 if key.xrdy_at else 1,
            "tk_own": True,  # the delta is in memory: no PFX hand-off
            "put": mb.put,
            "put_words": mb.put_words,
            "poll": mb.poll,
            "red": lds.red.ptr,
            "vals": al.vals.ptr,
            "tk_part": tk.part.ptr,
            "tk_prow": tk.prow.ptr,
            "xl": gl.xl.ptr,
            "fa": kl.fa.ptr,
            "qkl": kl.qkl.ptr,
            "decay": kl.decay.ptr,
            "vloc": kl.vloc.ptr,
            "ol": kl.ol.ptr,
            "beta": kl.beta.ptr,
            "xbuf": scratch + fx.Int64(lay["x"][0]),
            "args": {
                "prefix": prefix,
                "delta": delta,
                "blocks": blocks,
                "blk_sm": blk_sm,
                "blk_sr": blk_sr,
                "ares_nw": ares_nw,
                "ares_qk": ares_qk,
                "in_nw": in_nw,
                "w_in": w_in,
                "w_fb": w_fb,
                "conv_w": conv_w,
                "conv_st": conv_st,
                "cs_seq": cs_seq,
                "cs_dim": cs_dim,
                "cs_tok": cs_tok,
                "a_log": a_log,
                "dt_bias": dt_bias,
                "on_w": on_w,
                "rstate": rstate,
                "rs_seq": rs_seq,
                "st_idx": st_idx,
                "st_stride": st_stride,
                "num_acc": num_acc,
                "ring_kd": ring_kd,
                "ring_v": ring_v,
                "ring_beta": ring_beta,
                "core_out": core_out,
            },
        }
        for region in REGIONS + TOK_REGIONS:
            if const_expr(region in lay):
                c[region] = sreg(scratch, lay[region][0], region)
        on, tls = key.timeline, lds.tls.ptr
        c["on"], c["tls"] = on, tls
        stamp_begin(on, tls, tid, TL_POINTS)
        if bid < NA:
            if const_expr(key.nblocks == 0):
                # One token per CTA. Save the embedding in block zero and
                # publish its normalized row to the projection workgroups.
                if bid < s:
                    ld = tmix_loads(c, bid)
                    stage_tmix(c, bid, ld, None)
                    stamp(on, tls, tid, 3)
            elif const_expr(ar_tok):
                tok_stages(c, bid)
            else:
                if const_expr(key.ar_pre):
                    stage_slice_pre(c, bid, slice_loads(c, bid))
                else:
                    stage_slice(c, bid)
                stamp(on, tls, tid, 1)
                stage_gates(c, bid)
                stamp(on, tls, tid, 2)
                stage_mix(c, bid)
                stamp(on, tls, tid, 3)
        if bid >= NA:
            gi = bid - NA
            rg0 = 2 * gi
            rg1 = 2 * gi + 1
            ops0 = gemv_loads(c, rg0, range(PER_WAVE))
            # group 1's first ``pre`` chunks in flight before the XRDY poll
            pre = key.inproj if s <= XT else 0
            ops1 = gemv_loads(c, rg1, range(pre))
            wait_x(c)
            if const_expr(s <= XT):
                if const_expr(key.x_ahead > 0):
                    # (x_ahead) the stream runs under the x copy
                    xw = load_x_issue(c, 0, s)
                    ops1 = ops1 + gemv_loads(c, rg1, range(pre, pre + key.x_ahead))
                    load_x_store(c, 0, s, xw)
                else:
                    load_x(c, 0, s)
                stamp(on, tls, tid, 4)
                p4 = pre + key.x_ahead
                # the second group's first half in flight under the first's MFMAs
                ops1 = ops1 + gemv_loads(c, rg1, range(p4, max(p4, 4)))
                if const_expr(key.g1_early == 2):
                    ops1 = ops1 + gemv_loads(c, rg1, range(max(p4, 4), PER_WAVE))
                    stage_gemv(c, rg0, ops0, 0, s)
                    stamp(on, tls, tid, 5)
                elif const_expr(key.g1_early == 1):
                    late = list(range(max(p4, 4), PER_WAVE))
                    ops1 = ops1 + stage_gemv(c, rg0, ops0, 0, s, nxt=(rg1, late))
                    stamp(on, tls, tid, 5)
                else:
                    stage_gemv(c, rg0, ops0, 0, s)
                    stamp(on, tls, tid, 5)
                    ops1 = ops1 + gemv_loads(c, rg1, range(max(p4, 4), PER_WAVE))
                stage_gemv(c, rg1, ops1, 0, s)
                stamp(on, tls, tid, 6)
            else:
                # x a tile of XT rows at a time, a group's weights held over them
                stamp(on, tls, tid, 4)
                for t0, n in token_tiles(s, XT):
                    load_x(c, t0, n)
                    stage_gemv(c, rg0, ops0, t0, n)
                stamp(on, tls, tid, 5)
                ops1 = gemv_loads(c, rg1, range(PER_WAVE))
                for t0, n in token_tiles(s, XT):
                    load_x(c, t0, n)
                    stage_gemv(c, rg1, ops1, t0, n)
                stamp(on, tls, tid, 6)
        kda_tasks(c, on, tls)
        stamp_flush(on, tls, tl, tid, bid, TL_POINTS)

    @flyc.jit
    def launch(
        prefix: Int64,
        delta: Int64,
        blocks: Int64,
        blk_sm: Int32,
        blk_sr: Int32,
        ares_nw: Int64,
        ares_qk: Int64,
        in_nw: Int64,
        w_in: Int64,
        w_fb: Int64,
        conv_w: Int64,
        conv_st: Int64,
        cs_seq: Int32,
        cs_dim: Int32,
        cs_tok: Int32,
        a_log: Int64,
        dt_bias: Int64,
        on_w: Int64,
        rstate: Int64,
        rs_seq: Int32,
        st_idx: Int64,
        st_stride: Int32,
        num_acc: Int64,
        ring_kd: Int64,
        ring_v: Int64,
        ring_beta: Int64,
        core_out: Int64,
        scratch: Int64,
        layer: Int32,
        epoch: Int64,
        health: Int64,
        alarm: Int64,
        tl: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kda_pre(
            prefix,
            delta,
            blocks,
            blk_sm,
            blk_sr,
            ares_nw,
            ares_qk,
            in_nw,
            w_in,
            w_fb,
            conv_w,
            conv_st,
            cs_seq,
            cs_dim,
            cs_tok,
            a_log,
            dt_bias,
            on_w,
            rstate,
            rs_seq,
            st_idx,
            st_stride,
            num_acc,
            ring_kd,
            ring_v,
            ring_beta,
            core_out,
            scratch,
            layer,
            epoch,
            health,
            alarm,
            tl,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    ABI.check(kda_pre, launch)
    _BUILDS[key] = launch
    return launch


def ptr(t):
    return 0 if t is None else t.data_ptr()


def kda_pre(
    key: KdaPreBuild,
    *,
    prefix,
    delta,
    blocks,
    ares_nw,
    ares_qk,
    in_nw,
    w_in,
    w_fb,
    conv_w,
    conv_state,
    a_log,
    dt_bias,
    on_w,
    rstate,
    st_idx,
    num_acc,
    core_out,
    scratch,
    layer,
    epoch,
    health,
    alarm,
    tl=None,
    ring=None,
):
    """Host launcher. ``conv_state`` [slots, dim, state_len] or a transposed view
    of [slots, state_len, dim] (strides read); ``rstate`` [slots, 12, 128, 128]
    fp32; ``st_idx`` [R, >= L] int32 ([R, >= 1] with ``ring``, a
    ``KDAReplaySSMRing`` of >= R rows and length L, iff ``key.ring``);
    ``scratch`` zeroed before the step's first layer (tags are a layer's);
    ``epoch`` a device int32 bumped once a step and ``layer`` this launch's slot
    below ``TAG_SLOTS``."""
    assert key.ring == (ring is not None)
    if ring is not None:
        assert ring.rows >= key.tokens // key.qlen and ring.length == key.qlen
        assert ring.kd.shape[1:] == (NH, key.qlen, 2 * HD)
    f = build(key)
    _run_compiled(
        f,
        prefix.data_ptr(),
        ptr(delta),
        blocks.data_ptr(),
        blocks.stride(0),
        blocks.stride(1),
        ares_nw.data_ptr(),
        ares_qk.data_ptr(),
        in_nw.data_ptr(),
        w_in.data_ptr(),
        w_fb.data_ptr(),
        conv_w.data_ptr(),
        conv_state.data_ptr(),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        a_log.data_ptr(),
        dt_bias.data_ptr(),
        on_w.data_ptr(),
        rstate.data_ptr(),
        rstate.stride(0),
        st_idx.data_ptr(),
        st_idx.stride(0),
        num_acc.data_ptr(),
        ptr(ring.kd if ring is not None else None),
        ptr(ring.v if ring is not None else None),
        ptr(ring.beta if ring is not None else None),
        core_out.data_ptr(),
        scratch.data_ptr(),
        layer,
        epoch.data_ptr(),
        health.data_ptr(),
        alarm,
        ptr(tl),
        torch.cuda.current_stream(),
    )

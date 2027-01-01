# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""D1a ``dsa_pre``: one Kimi-K3.1 DSA layer from the AttnRes seam to the sparse
attention's and the indexer's inputs, for a spec-verify step (S rows) at TP8 +
DCP1. M1a's (``mla``) structure, with the DSA layer's formats:

One launch a layer, ``BLOCKS`` CTAs x ``THREADS`` threads:

    attn CTAs 0 .. 55   AttnRes + input_layernorm (``kda.stage_*``) -> bf16 x
                        rows, an XRDY flag a slice
    gemv CTAs 56 ..     fused_qkv_a (132 x 16 rows), the indexer's wk (8) and
                        wv (2), g_proj (96): task gi on gemv CTA gi, tasks
                        200 .. on attn CTAs 16 .. (after their AttnRes):
                        q_c | kv_c | k_pe -> QA, wk -> IKR (bf16 pairs); wv ->
                        ``iv_out``; the gate bf16(sigmoid(bf16 g)) ->
                        ``gate_out``
    norm (token t on CTA t)
                        q_a / kv_a RMSNorm: q_c -> plain bf16 rows, a QCR flag;
                        kv_c (normed) | k_pe -> the fp8_ds_mla record (e4m3
                        latent, pow2 per-128 scales, bf16 rope) when the slot
                        is >= 0; wk's LayerNorm (bias) -> ``ik_out``
    q_b (CTAs 64 ..)    q_nope -> QN (bf16 pairs); q_pe -> ``q_out`` [.., 512:]
    wq (a task a CTA)   the indexer query (q_c normed) -> ``iq_out``
    indexer prep (``idx``)
                        the MXFP4 key (norm's token) -> the indexer cache, its
                        top-k row reset to -1; the MXFP4 query (wq's tasks, a
                        32 group's two halves swapping amax through IQA) and
                        wv's FP32 head weights -> ``kimi_fp4_indexer``'s
                        scoring inputs
    W_UK (CTAs 208 ..)  (head, 128 latent columns) a CTA, a wave 16 of the
                        128 nope rows: bf16 W_UK_T against QN -> ``q_out``
                        [.., :512] bf16

The outputs are what the vLLM ops of ``runtime.dsa.prologue`` hand on: the
attention's bf16 query (``concat_mla_q``'s rows), the gate's sigmoid, the cache
record, and the indexer's projections (``KimiK3DSAIndexer.forward`` before
``kimi_fp4_indexer``). Elementwise roundings follow those ops (bf16 hand-offs;
the record is ``concat_and_cache_ds_mla_kernel``'s bit for bit on the same
normed row, the MXFP4 key and query ``fp4_indexer._quantize``'s on the same
bf16 rows); GEMV sums differ only in their order.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup import (
    _add,
    _permlane_swap,
)
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import Int32, Int64, T

from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import kda
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import (
    COLS,
    HIDDEN,
    LDS_PAD,
    MAX_S,
    NA,
    QC,
    XT,
    bf4_words,
    bf16r,
    ld_bf4,
    sigmoid,
    stage_gates,
    stage_mix,
    stage_slice,
    step_tag,
    vals_all,
    vals_words,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla import (
    ENTRY,
    GROWS,
    KVL,
    NH,
    NOPE,
    QCROW,
    QHD,
    QKV_A,
    QL,
    ROPE,
    ROWS,
    block_sum2,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.debug import (
    region_ids,
    stamp,
    stamp_begin,
    stamp_flush,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.mx import (
    FP4,
    clamp_fp8,
    code_ceil,
    mfma_scaled,
    pow2,
    rcp_pow2,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    CM_DEV,
    CM_NT,
    ballot,
    bf16_pair,
    bf_hi,
    bf_lo,
    butterfly,
    div_rn,
    fp8_pack4,
    hw_rsq,
    ld_i32,
    row_sum,
    rsrc,
    traced,
    uniform,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    KernelAbi,
    first_task,
    key_tuple,
    pair_layout,
    run_launch,
    source_digest,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.sync import (
    Mailbox,
    publish,
    rearm_sent4,
    sreg,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import gemv

IKD = 128  # the indexer's head dim (wk rows)
IVN = 32  # the indexer's heads (wv rows)
IQN = IVN * IKD  # 4096: wq rows
TOPK = 2048  # the indexer's top-k row (int32)
IK_PAGE = 64  # the indexer cache's slots a page
IK_SCALES = 4096  # a page's scale bytes past its MXFP4 payload
FP4_DIV = 6.0  # E2M1's largest magnitude
REC = KVL + 16 + 2 * ROPE  # 656: an fp8_ds_mla record (bytes)
REC_SCALE_W = KVL // 4  # the record's scale words (one f32 a 128 tile)
REC_ROPE_W = (KVL + 16) // 4  # its rope words
FP8_DIV = 448.0  # concat_and_cache_ds_mla_kernel's kFp8ScaleDivisor (gfx950)
SCALE_MIN = 1e-4
A_TASKS = QKV_A // ROWS  # 132
IK0 = A_TASKS  # wk's 8 tasks
IV0 = IK0 + IKD // ROWS  # wv's 2
G0 = IV0 + IVN // ROWS  # g_proj's 96
GEMV_TASKS = G0 + GROWS // ROWS  # 238
GEMV_CTAS = BLOCKS - NA  # 200
# the tasks past one a gemv CTA (38, g_proj's last): on attn CTAs XA0 .., after
# their AttnRes (idle until q_c is normed), not in front of the gemv CTAs' q_b / wq
XA0 = 16  # past the norm CTAs (token t on CTA t, S <= 16)
X_TASKS = GEMV_TASKS - GEMV_CTAS
QB_SUB = QHD // ROWS  # 12 tasks a head: 8 nope, 4 pe
QB_TASKS = NH * QB_SUB  # 144
QB0 = 64  # q_b's first CTA (the norm tasks on CTAs 0 .. S - 1)
IQ_TASKS = IQN // ROWS  # 256: one a CTA
UK_Q = 4  # latent quarters (128 columns) a head
UK_TASKS = NH * UK_Q  # 48
UK0 = QB0 + QB_TASKS  # W_UK's first CTA (208)
IQ0 = UK0  # wq: task i on CTA 208 + i (mod 256), first on the W_UK CTAs
UK_KW = NOPE // WAVES  # 16 nope rows a wave
# timeline points: start, slice, gate, mix, gemv, extra task, norm, q_b, wq, W_UK
TL_POINTS = 10
# DsaPreBuild.opt bits:
#   1  AttnRes: every round's slice loads (blocks, prefix, delta) issued at once,
#      not a round's after the previous round's stores
#   4  W_UK: q_nope k-major in LDS, four tokens a load
#   8  the q_b and W_UK CTAs' wq weights (and W_UK's) issued with their
#      previous stage's weights, not after that stage; q_b's wq on q_b's
#      LDS q_c rows
#   16 W_UK: a lane's two columns as one packed FMA
# (1, 4, 8 bit-equal to 0; 16 is bit-equal only where the compiler contracts
# the unpacked a + q * w into an FMA too (default fp-contract), so compare it
# against 0 by tolerance; 1 x 128K, 1 GPU, 8 weight sets: 8 rows 30.7 -> 29.7 us,
# 12 rows 35.3 -> 33.2, 16 rows 37.7 -> 34.1)
OPT_SLICE = 1
OPT_UKV = 4
OPT_IQ = 8
OPT_UKP = 16
OPT_TOKEN = 32  # run K1's token-major AttnRes producer
OPT_EARLY_QC = 64  # publish the normalized query before packing cache rows
OPT_NORM_PRELOAD = 128  # issue all norm weights and slots before waiting on QA
DSA_PRE_OPT = OPT_SLICE | OPT_UKV | OPT_IQ | OPT_UKP

assert X_TASKS > 0 and XA0 + X_TASKS <= NA and QB0 >= MAX_S and UK0 + UK_TASKS == BLOCKS
assert IQ_TASKS == BLOCKS and NOPE % WAVES == 0 and QL % (4 * 384) == 0

_STREAM = fx.Stream(None)
REGIONS = ("part", "wgt", "msq", "xrdy", "qa", "qcr", "qn", "ikr", "iqa", "idr")
_SOURCES = source_digest(".")


@dataclass(frozen=True)
class DsaPreBuild:
    tokens: int  # S
    nblocks: int  # AttnRes block sources (the prefix is one more)
    delta: bool
    eps: float = 1e-5  # AttnRes norm
    out_eps: float = 1e-5  # input_layernorm
    q_eps: float = 1e-5  # q_a_layernorm
    kv_eps: float = 1e-5  # kv_a_layernorm
    k_eps: float = 1e-5  # the indexer key's LayerNorm
    timeline: bool = False
    # debug: the normed kv_c rows -> scratch ``kvn`` (the record's input)
    dump: bool = False
    # the indexer's prep (``kimi_fp4_indexer``'s key store, top-k reset, query
    # quantize and head weights times ``iw_scale``) in this launch
    idx: bool = False
    iw_scale: float = 1.0
    opt: int = DSA_PRE_OPT
    tiled: bool = False
    score_ctas: int = 0  # 256 for one rank-owned TP8 causal row
    pair_iq: bool = False  # 128 paired query tasks and early indexer page loads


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
        "w_qkv",
        "w_g",
        "w_ik",
        "w_iv",
        "q_nw",
        "kv_nw",
        "ik_nw",
        "ik_nb",
        "w_qb",
        "w_iq",
        "w_uk",
        "uk_sh",
        "uk_sk",
        "kv_cache",
        "kv_sb",
        "kv_ss",
        "kv_bs",
        "slots",
        "gate_out",
        "q_out",
        "iq_out",
        "ik_out",
        "iv_out",
        "ik_cache",
        "ik_cs",
        "islots",
        "topk",
        "iq_pay",
        "iq_sc",
        "iw_out",
        "scratch",
        "layer",
        "epoch",
        "health",
        "alarm",
        "tl",
        "score_logits",
        "score_table",
        "score_end",
        "score_last",
        "score_row",
        "score_pitch",
    )
)


# One descriptor at the end of a KDA table. All other entries are pointers
# or 64-bit strides, the same width as a table word.
EXIT_FIELDS = tuple(
    name
    for name in ABI.names
    if name not in {"delta", "epoch", "health", "alarm", "tl"}
)
EXIT_INTS = frozenset(
    {
        "blk_sm",
        "blk_sr",
        "uk_sh",
        "uk_sk",
        "kv_ss",
        "kv_bs",
        "layer",
        "score_last",
        "score_row",
        "score_pitch",
    }
)


def scratch_layout(key: DsaPreBuild) -> dict:
    s, ns = key.tokens, key.nblocks + 1
    pairs = {
        "idr": BLOCKS if key.score_ctas else 0,
        "part": NA * s * ns * 2,
        "wgt": s * (ns + 1),
        "msq": NA * s,
        "xrdy": NA,
        "qa": s * QKV_A // 2,
        "qcr": s,
        "qn": s * NH * NOPE // 2,
        "ikr": s * IKD // 2,
        "iqa": s * IQ_TASKS if key.idx else 0,
    }
    lay = pair_layout(pairs.items())
    end = max(o + n for o, n in lay.values())
    # the plain bf16 rows (not pairs), 16 B aligned: x, the normed q_c, the
    # normed kv_c (``dump``)
    lay["x"] = ((end + 15) // 16 * 16, s * HIDDEN * 2)
    lay["qc"] = (lay["x"][0] + s * HIDDEN * 2, s * QL * 2)
    lay["kvn"] = (lay["qc"][0] + s * QL * 2, s * KVL * 2)
    return lay


def scratch_bytes(key: DsaPreBuild) -> int:
    return max(o + n for o, n in scratch_layout(key).values())


def max_build() -> DsaPreBuild:
    """The largest layout a served build takes (``MonoRunner``'s scratch)."""
    return DsaPreBuild(tokens=16, nblocks=8, delta=True, dump=True, idx=True)


# ---------------------------------------------------------------- AttnRes
# (OPT_SLICE) ``kda.stage_slice`` on words loaded up front: the same
# arithmetic and order.
def _raw4(ptr, i):
    """bf16 elements i .. i + 4 as two raw words (``kda.ld_bf4``'s load)."""
    return fx.Vector(bo.buffer_load(rsrc(ptr), i // 2, vec_width=2, dtype=T.i32))


def _f4(w):
    return [bf_lo(w[0]), bf_hi(w[0]), bf_lo(w[1]), bf_hi(w[1])]


def slice_loads(c, task):
    """Slice ``task``'s block, prefix and delta words of every round, then the
    round-invariant ares_nw / ares_qk words (THREADS % QC == 0)."""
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
            _raw4(
                a["blocks"], t * a["blk_sm"] + fx.min(src, nb - 1) * a["blk_sr"] + col
            )
        )
        pre.append(_raw4(a["prefix"], t * HIDDEN + col))
        if const_expr(c["delta"]):
            dl.append(_raw4(a["delta"], t * HIDDEN + col))
    col0 = c0 + (fx.min(tid, n - 1) % QC) * 4
    return {
        "blk": blk,
        "pre": pre,
        "dl": dl,
        "w": _raw4(a["ares_nw"], col0),
        "q": _raw4(a["ares_qk"], col0),
    }


@traced
def stage_slice_pre(c, task, ld):
    """``kda.stage_slice`` (no block write) on the words ``ld``
    (``slice_loads``)."""
    s, ns, nb, tid, lane = c["S"], c["NS"], c["NB"], c["tid"], c["lane"]
    a = c["args"]
    c0 = task * COLS
    n = s * ns * QC
    w = _f4(ld["w"])
    q = _f4(ld["q"])
    for i in range_constexpr((n + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, n - 1)
        live = (tid + THREADS * i) < n
        row = e // QC
        t = row // ns
        src = row % ns
        col = c0 + (e % QC) * 4
        is_pre = src == nb
        blk = _f4(ld["blk"][i])
        pre = _f4(ld["pre"][i])
        if const_expr(c["delta"]):
            dl = _f4(ld["dl"][i])
            pre = [bf16r(pre[j] + dl[j]) for j in range(4)]
            if live & is_pre:
                bo.buffer_store(
                    bf4_words(pre), rsrc(a["prefix"]), (t * HIDDEN + col) // 2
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


# ---------------------------------------------------------------- gemv CTAs
def proj_loads(c, task):
    """Task ``task``'s 16 weight rows (fused_qkv_a, wk, wv, then g_proj) for
    this wave; a task past the last loads the last."""
    a = c["args"]
    task = fx.min(task, GEMV_TASKS - 1)
    is_k = uniform((task >= IK0).select(fx.Int32(1), fx.Int32(0)))
    is_v = uniform((task >= IV0).select(fx.Int32(1), fx.Int32(0)))
    is_g = uniform((task >= G0).select(fx.Int32(1), fx.Int32(0)))
    w = (
        a["w_qkv"]
        + fx.Int64(is_k) * (a["w_ik"] - a["w_qkv"])
        + fx.Int64(is_v) * (a["w_iv"] - a["w_ik"])
        + fx.Int64(is_g) * (a["w_g"] - a["w_iv"])
    )
    row0 = (task - is_k * IK0 - is_v * (IV0 - IK0) - is_g * (G0 - IV0)) * ROWS
    if c.get("tiled", False):
        return gemv.tiled_loads(c["lane"], c["wave"], w, row0, HIDDEN)
    return gemv.loads(c["lane"], c["wave"], w, row0, HIDDEN)


def wave_word(chunk, pair, lane):
    """Four dwords per lane in kda.native_ix order."""
    return (chunk * 128 + pair * 64 + lane) * 4


def wave_regs(c, src, k):
    """Two packed BF16 loads per 128-column chunk, in native_ix order."""
    # End the wave-local flag polling region before consuming X or QC.
    llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)
    desc = rsrc(src)
    per, n = gemv.chunks(k)
    xs = []
    for i in range(per):
        ch = c["wave"] + WAVES * i
        if per * WAVES != n:
            ch = fx.min(ch, n - 1)
        xs.append(
            [
                fx.Vector(
                    bo.buffer_load(
                        desc,
                        wave_word(ch, p, c["lane"]),
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                for p in range(2)
            ]
        )
    # Keep every load ahead of the MFMA dependency chain.
    rocdl.sched_barrier(0)
    return xs


def wave_mm(c, k, xs, ops):
    """Identical 16x16x32 inputs for the eight live columns of each MFMA."""
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    per, n = gemv.chunks(k)
    for i in range(per):
        live = c["wave"] + WAVES * i < n
        for q in range(4):
            v = xs[i][q // 2]
            if q % 2:
                v = kda.native_odd(v)
            # The clamped second Q_C load on waves 4..7 is padding.
            if per * WAVES != n:
                v = fx.Vector.from_elements(
                    [live.select(v[d], fx.Int32(0)) for d in range(4)], fx.Int32
                )
            acc = kda.mfma_bf16(
                ops[i][q].bitcast(fx.BFloat16), v.bitcast(fx.BFloat16), acc
            )
    return acc


@traced
def wait_wave_qc(c):
    # All lanes read the same tokens after their own wave has acquired them.
    if c["lane"] < 8:
        c["poll"]([(c["qcr"], c["lane"], 1)])


@traced
def stage_proj(c, task, ops, t0, n):
    """Task ``task`` against the LDS x (tokens t0 .. t0 + n): q_c | kv_c | k_pe
    rows -> QA, wk rows -> IKR, wv rows -> ``iv_out``, g rows -> the gate."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    a = c["args"]
    if const_expr(c.get("native_x", False)):
        x = wave_regs(c, c["xbuf"], HIDDEN)
        acc = wave_mm(c, HIDDEN, x, ops)
    else:
        acc = gemv.mfmas(lane, wave, c["xl"], HIDDEN + LDS_PAD, HIDDEN, n, ops)
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    r2 = tid % 8
    tt = tid // 8
    live = (tid < 8 * n) & (task < GEMV_TASKS)
    v0 = bf16r(row_sum(red, 2 * r2, fx.min(tt, n - 1)))
    v1 = bf16r(row_sum(red, 2 * r2 + 1, fx.min(tt, n - 1)))
    t = t0 + tt
    if live & (task < IK0):
        at = t * QKV_A + task * ROWS + 2 * r2
        if const_expr("qa_all" in c):
            for p in range_constexpr(8):
                c["put_bf"](c["qa_all"][p], at, [v0, v1])
        else:
            c["put_bf"](c["qa"], at, [v0, v1])
    if live & (task >= IK0) & (task < IV0):
        c["put_bf"](c["ikr"], t * IKD + (task - IK0) * ROWS + 2 * r2, [v0, v1])
    if live & (task >= IV0) & (task < G0):
        col = (task - IV0) * ROWS + 2 * r2
        bo.buffer_store(bf16_pair(v0, v1), rsrc(a["iv_out"]), (t * IVN + col) // 2)
    if live & (task >= G0):
        col = (task - G0) * ROWS + 2 * r2
        g = bf16_pair(sigmoid(v0), sigmoid(v1))
        bo.buffer_store(g, rsrc(a["gate_out"]), (t * GROWS + col) // 2)
    if const_expr(c["idx"]):  # noqa: SIM102 (compile-time, then traced)
        if live & (task >= IV0) & (task < G0):
            # the indexer's head weights: weights.float() * weight_scale
            col = (task - IV0) * ROWS + 2 * r2
            ws = fx.Float32(c["iw_scale"])
            bo.buffer_store(
                fx.Vector.from_elements([v0 * ws, v1 * ws], fx.Float32),
                rsrc(a["iw_out"]),
                t * IVN + col,
                cache_modifier=c["score_cm"],
            )
    gpu.barrier()


@traced
def gemv_tasks(c, gi):
    """Gemv CTA ``gi``: task gi (weights issued before x lands)."""
    s, on, tls, tid = c["S"], c["on"], c["tls"], c["tid"]
    ops0 = proj_loads(c, gi)
    if const_expr(c.get("native_x", False)):
        # Each wave acquires just its seven chunks. No other wave
        # consumes the corresponding registers before the reduction.
        if c["lane"] < HIDDEN // (WAVES * gemv.KCH):
            c["poll"]([(c["xrdy"], c["wave"] + WAVES * c["lane"], 1)])
        stage_proj(c, gi, ops0, 0, 8)
    else:
        kda.wait_x(c)
        for t0, n in gemv.token_tiles(s, XT):
            kda.load_x(c, t0, n)
            stage_proj(c, gi, ops0, t0, n)
    stamp(on, tls, tid, 4)


@traced
def extra_task(c, j, ops):
    """Attn CTA XA0 + ``j`` after its AttnRes: gemv task GEMV_CTAS + j."""
    s, on, tls, tid = c["S"], c["on"], c["tls"], c["tid"]
    task = GEMV_CTAS + j
    kda.wait_x(c)
    for t0, n in gemv.token_tiles(s, XT):
        kda.load_x(c, t0, n)
        stage_proj(c, task, ops, t0, n)
    stamp(on, tls, tid, 5)


# ---------------------------------------------------------------- norm
def _fmax(a, b):
    return fx.max(a, b)


def _absf(v):
    """fabsf: the sign bit cleared."""
    return (v.bitcast(fx.Int32) & fx.Int32(0x7FFFFFFF)).bitcast(fx.Float32)


def mxfp4_scale(am):
    """A 32 group's e8m0 code and 1 / scale from its amax (``fp4_indexer.
    _quantize``: the power of two >= max(amax / 6, 1e-4))."""
    sc = fx.max(
        div_rn(am, fx.Float32(FP4_DIV), fx.Float32(1.0 / FP4_DIV)),
        fx.Float32(SCALE_MIN),
    )
    code = code_ceil(sc)
    return code, rcp_pow2(code)


# E2M1 levels 0, .5, 1, 1.5, 2, 3, 4, 6: the midpoints, ties to the even code
_E2M1_CUTS = ((0.25, False), (0.75, True), (1.25, False), (1.75, True),
              (2.5, False), (3.5, True), (5.0, False))  # fmt: skip


def mxfp4_code(x):
    """The E2M1 nibble of ``x`` (already over its group's scale)."""
    a = _absf(x)
    code = fx.Int32(0)
    for cut, ge in _E2M1_CUTS:
        hit = (a >= fx.Float32(cut)) if ge else (a > fx.Float32(cut))
        code = code + hit.select(fx.Int32(1), fx.Int32(0))
    neg = (x < fx.Float32(0.0)) & (code != 0)
    return code | neg.select(fx.Int32(8), fx.Int32(0))


@traced
def stage_ikey(c, t, y, pre_slot=None):
    """Token t's indexer key (``y``: elements 4 (tid % 32) .., LayerNormed bf16)
    -> MXFP4 in the indexer cache at its slot (``_store_key``'s page layout:
    4 x 1024 B payload, then AITER's transposed 16 x 4 scale tile), and its
    top-k row reset to -1 (``store_keys_and_reset``)."""
    tid, a = c["tid"], c["args"]
    am = fx.max(fx.max(_absf(y[0]), _absf(y[1])), fx.max(_absf(y[2]), _absf(y[3])))
    am = butterfly(am, (4, 2, 1), op=_fmax)  # a 32 group: 8 lanes
    code, inv = mxfp4_scale(am)
    q = [mxfp4_code(y[j] * inv) for j in range(4)]
    h = q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12)
    if const_expr(pre_slot is not None):
        islot = pre_slot
    else:
        islot = uniform(ld_i32(a["islots"], t * 2))
    if (tid < 32) & (islot >= 0):
        g = tid // 8
        off = islot % IK_PAGE
        base = a["ik_cache"] + fx.Int64(islot // IK_PAGE) * a["ik_cs"]
        bo.buffer_store(
            fx.Int32(h).to(fx.Uint16),
            rsrc(base),
            (g * 1024 + off * 16) // 2 + tid % 8,
            cache_modifier=c["score_cm"],
        )
        if tid % 8 == 0:
            at = IK_SCALES + g * 64 + (off % 16) * 4 + off // 16
            bo.buffer_store(
                fx.Int32(code).to(fx.Uint8),
                rsrc(base),
                at,
                cache_modifier=c["score_cm"],
            )
    m1 = fx.Int32(-1)
    bo.buffer_store(
        fx.Vector.from_elements([m1, m1, m1, m1], fx.Int32),
        rsrc(a["topk"]),
        t * TOPK + tid * 4,
    )


@traced
def stage_norm(c, t):
    """Token t: q_c (threads 0 .. 383, 4 columns each) and kv_c (384 ..) RMSNorm;
    q_c -> plain bf16 row + QCR; kv_c | k_pe -> the fp8_ds_mla record; wk's
    row (threads 0 .. 31) LayerNorm -> ``ik_out``."""
    tid, a = c["tid"], c["args"]
    is_q = tid < QL // 4
    col = is_q.select(tid * 4, QL + (tid - QL // 4) * 4)
    pe = QL + KVL + fx.min(tid, ROPE // 4 - 1) * 4
    kc = (tid % 32) * 4
    preload = c["opt"] & OPT_NORM_PRELOAD
    early_qc = c["opt"] & OPT_EARLY_QC
    pre_slot = None
    if const_expr(preload):
        nw = ld_bf4(a["q_nw"], fx.min(tid, QL // 4 - 1) * 4)
        kw = ld_bf4(a["kv_nw"], fx.max(tid - QL // 4, 0) * 4)
        lw = ld_bf4(a["ik_nw"], kc)
        lb = ld_bf4(a["ik_nb"], kc)
        slot = uniform(ld_i32(a["slots"], t * 2))
        if const_expr(c["idx"]):
            pre_slot = uniform(ld_i32(a["islots"], t * 2))
    got = c["poll"](
        [
            (c["qa"], (t * QKV_A + col) // 2, 2),
            (c["qa"], (t * QKV_A + pe) // 2, 2),
            (c["ikr"], (t * IKD + kc) // 2, 2),
        ]
    )
    w = got[0]
    v = [bf_lo(w[0]), bf_hi(w[0]), bf_lo(w[1]), bf_hi(w[1])]
    sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]
    qs, kvs = block_sum2(c, sq)
    rq = hw_rsq(qs * fx.Float32(1.0 / QL) + fx.Float32(c["q_eps"]))
    rkv = hw_rsq(kvs * fx.Float32(1.0 / KVL) + fx.Float32(c["kv_eps"]))
    if const_expr(not preload):
        nw = ld_bf4(a["q_nw"], fx.min(tid, QL // 4 - 1) * 4)
        kw = ld_bf4(a["kv_nw"], fx.max(tid - QL // 4, 0) * 4)
    qn = [bf16r(v[j] * rq * nw[j]) for j in range(4)]
    kn = [bf16r(v[j] * rkv * kw[j]) for j in range(4)]
    reg_qc = c.get("native_x", False)
    if is_q:
        at_q = t * QL + tid * 4
        if const_expr(reg_qc):
            at_q = kda.native_ix(tid // 32, t, (tid % 32) * 4)
        bo.buffer_store(
            bf4_words(qn),
            rsrc(c["qc"]),
            at_q // 2,
            cache_modifier=CM_DEV,
        )
    if const_expr(early_qc):
        # QCR guards only the normalized query. No cache consumer runs until
        # the launch ends, so query projections can overlap cache packing.
        publish(c["put"], c["qcr"], t, fx.Int32(1), tid == 0)
    if const_expr(c["dump"]):  # noqa: SIM102 (compile-time, then traced)
        if tid >= QL // 4:
            bo.buffer_store(
                bf4_words(kn), rsrc(c["kvn"]), (t * KVL + (tid - QL // 4) * 4) // 2
            )
    # concat_and_cache_ds_mla_kernel: a 128 tile's amax over its 32 threads
    # (lane halves of waves 6, 7), scale = pow2 >= max(amax / 448, 1e-4), the
    # e4m3 of value / scale (the division by a power of two: a multiply)
    ak = [_absf(x) for x in kn]
    am = fx.max(fx.max(ak[0], ak[1]), fx.max(ak[2], ak[3]))
    am = butterfly(am, (16, 8, 4, 2, 1), op=_fmax)
    sc = fx.max(
        div_rn(am, fx.Float32(FP8_DIV), fx.Float32(1.0 / FP8_DIV)),
        fx.Float32(SCALE_MIN),
    )
    code = code_ceil(sc)
    inv = rcp_pow2(code)
    if const_expr(not preload):
        slot = uniform(ld_i32(a["slots"], t * 2))
    if slot >= 0:
        blk = slot // a["kv_bs"]
        off = slot % a["kv_bs"]
        base = (
            a["kv_cache"]
            + fx.Int64(blk) * fx.Int64(a["kv_sb"])
            + fx.Int64(off) * fx.Int64(a["kv_ss"])
        )
        if tid >= QL // 4:
            j = tid - QL // 4
            word = fp8_pack4(*[clamp_fp8(kn[e] * inv) for e in range(4)])
            bo.buffer_store(word, rsrc(base), j)
            if j % 32 == 0:
                bo.buffer_store(pow2(code), rsrc(base), REC_SCALE_W + j // 32)
        if tid < ROPE // 4:
            p = got[1]
            bo.buffer_store(
                fx.Vector.from_elements([p[0], p[1]], fx.Int32),
                rsrc(base),
                REC_ROPE_W + 2 * tid,
            )
    # the indexer key: F.layer_norm (biased variance, fp32) -> bf16
    kv = got[2]
    x = [bf_lo(kv[0]), bf_hi(kv[0]), bf_lo(kv[1]), bf_hi(kv[1])]
    s1 = butterfly(x[0] + x[1] + x[2] + x[3], (16, 8, 4, 2, 1))
    mean = s1 * fx.Float32(1.0 / IKD)
    d = [x[j] - mean for j in range(4)]
    s2 = butterfly(d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + d[3] * d[3],
                   (16, 8, 4, 2, 1))  # fmt: skip
    rs = hw_rsq(s2 * fx.Float32(1.0 / IKD) + fx.Float32(c["k_eps"]))
    if const_expr(not preload):
        lw = ld_bf4(a["ik_nw"], kc)
        lb = ld_bf4(a["ik_nb"], kc)
    y = [bf16r(d[j] * rs * lw[j] + lb[j]) for j in range(4)]
    if tid < 32:
        bo.buffer_store(bf4_words(y), rsrc(a["ik_out"]), (t * IKD + kc) // 2)
    if const_expr(c["idx"]):
        stage_ikey(c, t, y, pre_slot)
    if const_expr(not early_qc):
        publish(c["put"], c["qcr"], t, fx.Int32(1), tid == 0)
    gpu.barrier()


# ---------------------------------------------------------------- q_b, wq
@traced
def wait_qc(c):
    """Every token's normed q_c row stored (its QCR flag)."""
    s, tid = c["S"], c["tid"]
    if tid < s:
        c["poll"]([(c["qcr"], tid, 1)])
    gpu.barrier()


def qb_loads(c, task):
    if c.get("tiled", False):
        return gemv.tiled_loads(
            c["lane"], c["wave"], c["args"]["w_qb"], task * ROWS, QL
        )
    return gemv.loads(c["lane"], c["wave"], c["args"]["w_qb"], task * ROWS, QL)


def iq_loads(c, task):
    if c.get("tiled", False):
        return gemv.tiled_loads(
            c["lane"], c["wave"], c["args"]["w_iq"], task * ROWS, QL
        )
    return gemv.loads(c["lane"], c["wave"], c["args"]["w_iq"], task * ROWS, QL)


@traced
def stage_qb(c, task, ops):
    """q_b rows 16 task ..: head h = task / 12, its nope rows (sub < 8) -> QN or
    pe rows -> ``q_out``'s rope columns (bf16)."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    a = c["args"]
    h = task // QB_SUB
    sub = task % QB_SUB
    if const_expr(c.get("native_x", False)):
        wait_wave_qc(c)
    else:
        wait_qc(c)
    for t0, n in gemv.token_tiles(s):
        if const_expr(c.get("native_x", False)):
            xs = wave_regs(c, c["qc"], QL)
            acc = wave_mm(c, QL, xs, ops)
        else:
            gemv.dev_rows_to_lds(tid, c["qc"], QL, n, c["xl"], QCROW, t0=t0)
            acc = gemv.mfmas(lane, wave, c["xl"], QCROW, QL, n, ops)
        fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
        gpu.barrier()
        r2 = tid % 8
        tt = fx.min(tid // 8, n - 1)
        v0 = row_sum(red, 2 * r2, tt)
        v1 = row_sum(red, 2 * r2 + 1, tt)
        if (tid < 8 * n) & (sub < NOPE // ROWS):
            at = ((t0 + tt) * NH + h) * NOPE + sub * ROWS + 2 * r2
            c["put_bf"](c["qn"], at, [v0, v1])
        if (tid < 8 * n) & (sub >= NOPE // ROWS):
            col = KVL + (sub - NOPE // ROWS) * ROWS + 2 * r2
            bo.buffer_store(
                bf16_pair(v0, v1),
                rsrc(a["q_out"]),
                (((t0 + tt) * NH + h) * ENTRY + col) // 2,
            )
        gpu.barrier()


@traced
def stage_iq(c, task, ops, lds_qc=False):
    """The indexer's wq rows 16 task .. against the normed q_c -> ``iq_out``
    (bf16). ``lds_qc``: the rows are in LDS already (``stage_qb``'s, one
    token tile)."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    a = c["args"]
    if const_expr(not lds_qc):
        wait_qc(c)
    for t0, n in gemv.token_tiles(s):
        if const_expr(not lds_qc):
            gemv.dev_rows_to_lds(tid, c["qc"], QL, n, c["xl"], QCROW, t0=t0)
        acc = gemv.mfmas(lane, wave, c["xl"], QCROW, QL, n, ops)
        fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
        gpu.barrier()
        if const_expr(c["score_ctas"]):
            if tid < 64:
                r2 = tid % 8
                tt = fx.min(tid // 8, n - 1)
                v0 = row_sum(red, 2 * r2, tt)
                v1 = row_sum(red, 2 * r2 + 1, tt)
                at = (t0 + tt) * IQN + task * ROWS + 2 * r2
                bo.buffer_store(bf16_pair(v0, v1), rsrc(a["iq_out"]), at // 2)
                iq_fp4(c, task, t0 + tt, bf16r(v0), bf16r(v1), tid < 8 * n)
        else:
            r2 = tid % 8
            tt = fx.min(tid // 8, n - 1)
            v0 = row_sum(red, 2 * r2, tt)
            v1 = row_sum(red, 2 * r2 + 1, tt)
            if tid < 8 * n:
                at = (t0 + tt) * IQN + task * ROWS + 2 * r2
                bo.buffer_store(bf16_pair(v0, v1), rsrc(a["iq_out"]), at // 2)
            if const_expr(c["idx"]):
                iq_fp4(c, task, t0 + tt, bf16r(v0), bf16r(v1), tid < 8 * n)
        if const_expr(c["score_ctas"]):
            publish(c["put"], c["idr"], c["bid"], fx.Int32(1), tid == 0)
        else:
            gpu.barrier()


@traced
def paired_iq(c, pair, left, right, lds_qc=False):
    """Keep a complete 32-column scale group in one workgroup.

    At S=8 the high eight token lanes of each MFMA are unused. Store the
    second task there and keep the eight partial sums in their original
    order. A 16-lane group then owns all 32 outputs for one token.
    """
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    if const_expr(c.get("native_x", False)):
        # The 16 workers shared with Q_B already acquired Q_C in
        # stage_qb. Reload in the same waves after the Q_B reduction.
        if const_expr(not lds_qc):
            wait_wave_qc(c)
        xs = wave_regs(c, c["qc"], QL)
        a = wave_mm(c, QL, xs, left)
        b = wave_mm(c, QL, xs, right)
    else:
        if const_expr(not lds_qc):
            wait_qc(c)
            gemv.dev_rows_to_lds(tid, c["qc"], QL, 8, c["xl"], QCROW)
        a = gemv.mfmas(lane, wave, c["xl"], QCROW, QL, 8, left)
        b = gemv.mfmas(lane, wave, c["xl"], QCROW, QL, 8, right)
    if (lane & 15) < 8:
        fx.ptr_store(a, red + (wave * 64 + lane) * 4)
        fx.ptr_store(b, red + (wave * 64 + lane + 8) * 4)
    gpu.barrier()
    if tid < 128:
        row = tid // 16
        half = (tid >> 3) & 1
        t = row + half * 8
        r2 = tid & 7
        task = pair * 2 + half
        v0 = row_sum(red, 2 * r2, t)
        v1 = row_sum(red, 2 * r2 + 1, t)
        at = row * IQN + task * ROWS + 2 * r2
        bo.buffer_store(bf16_pair(v0, v1), rsrc(c["args"]["iq_out"]), at // 2)
        iq_fp4(c, task, row, bf16r(v0), bf16r(v1), tid < 128)
    publish(c["put"], c["idr"], c["bid"], fx.Int32(1), tid == 0)


@traced
def iq_fp4(c, task, t, v0, v1, live):
    """Token t's indexer query rows 16 task .. (two a lane, bf16) -> MXFP4
    (``_quantize_query``'s layout: [S, 32 heads, 64 B], scales [S, 4 groups,
    16, 4]). A 32 group is two tasks: each publishes its half's amax (IQA) and
    takes its partner's. The half-1 task writes the group's pad scale byte
    (heads 32 .. 63 of the 64-head tile: 0)."""
    tid, a = c["tid"], c["args"]
    half = task % 2
    if const_expr(c.get("pair_iq", False)):
        am = butterfly(fx.max(_absf(v0), _absf(v1)), (8, 4, 2, 1), op=_fmax)
        code, inv = mxfp4_scale(am)
    else:
        am = butterfly(fx.max(_absf(v0), _absf(v1)), (4, 2, 1), op=_fmax)
        if live & (tid % 8 == 0):
            c["put"](c["iqa"], t * IQ_TASKS + task, am)
        other = c["poll"]([(c["iqa"], t * IQ_TASKS + task + 1 - 2 * half, 1)])
        code, inv = mxfp4_scale(fx.max(am, other[0][0].bitcast(fx.Float32)))
    b = mxfp4_code(v0 * inv) | (mxfp4_code(v1 * inv) << 4)
    r2 = tid % 8
    h = task // 8
    g = (task % 8) // 2
    if live:
        at = t * (IQN // 2) + task * 8 + r2
        bo.buffer_store(
            fx.Int32(b).to(fx.Uint8),
            rsrc(a["iq_pay"]),
            at,
            cache_modifier=c["score_cm"],
        )
    if live & (r2 == 0):
        sc = (half == 0).select(code, fx.Int32(0))
        at = t * 256 + g * 64 + (h % 16) * 4 + 2 * half + h // 16
        bo.buffer_store(
            fx.Int32(sc).to(fx.Uint8),
            rsrc(a["iq_sc"]),
            at,
            cache_modifier=c["score_cm"],
        )


# ---------------------------------------------------------------- FP4 scoring
def score_load(c, p, last, table, pages):
    """The 64 keys and four scale planes of one page, as in fp4_indexer_logits."""
    lane, a = c["lane"], c["args"]
    ln, g = lane & 15, (lane >> 4) & 3
    page = fx.Int32(
        bo.buffer_load(
            table, fx.min(p, pages - 1), vec_width=1, dtype=T.i32, is_scalar=True
        )
    )
    phys = fx.min(fx.max(uniform(page), fx.Int32(0)), last)
    address = a["ik_cache"] + fx.Int64(phys) * a["ik_cs"]
    live = (p < pages).select(fx.Int32(1), fx.Int32(0))
    r = rsrc(address, fx.Int64(live * IK_SCALES))
    scales = rsrc(address + IK_SCALES, fx.Int64(live * 256))
    sc = bo.buffer_load(
        scales, g * 16 + ln, vec_width=1, dtype=T.i32, cache_modifier=CM_DEV
    )
    keys = [
        bo.buffer_load(
            r,
            g * 256 + ln * 4 + nt * 64,
            vec_width=4,
            dtype=T.i32,
            cache_modifier=CM_DEV,
        )
        for nt in range(4)
    ]
    return keys + [sc]


def score_tile(c, p, keys, q, qs, wt, out):
    """Keep the shipped lane FMA order, permlane reductions and score address."""
    zero = fx.Vector.filled(4, 0.0, fx.Float32)

    def mm(nt):
        rocdl.s_setprio(1)
        kv, kvs = fx.Vector(keys[nt]), fx.Int32(keys[4])
        accs = [
            mfma_scaled(q[mi], kv, zero, qs, kvs, FP4, FP4, mi, nt) for mi in range(2)
        ]
        rocdl.s_setprio(0)
        return accs

    tile = []
    accs = mm(0)
    for nt in range(4):
        cur = accs
        if nt < 3:
            accs = mm(nt + 1)
            rocdl.sched_barrier(0)
        total = None
        for mi in range(2):
            for e in range(4):
                v = fx.max(fx.Float32(cur[mi][e]), fx.Float32(0.0))
                w = wt[mi][e]
                # gfx950 needs two wait states before permlane. Keep
                # the producing VALU ops visible to LLVM's hazard pass.
                total = (
                    fx.Float32(v) * fx.Float32(w)
                    if total is None
                    else fx.Float32(fmath.fma(v, fx.Float32(w), total))
                )
        tile.append(total)
    x, y = _permlane_swap(rocdl.permlane32_swap, tile[0], tile[2])
    lo = x + y
    x, y = _permlane_swap(rocdl.permlane32_swap, tile[1], tile[3])
    hi = x + y
    x, y = _permlane_swap(rocdl.permlane16_swap, lo, hi)
    bo.buffer_store(fx.Float32(_add(x, y)), out, p * IK_PAGE + c["lane"])


def score_pages(c, j, pages, table, last):
    """Resolve the first four physical pages before waiting for the query."""
    parts = c["score_ctas"] * WAVES
    return [
        fx.min(
            fx.max(
                uniform(ld_i32(table, fx.min(j + k * parts, fx.max(0, pages - 1)))),
                fx.Int32(0),
            ),
            last,
        )
        for k in range(4)
    ]


def score_fetch(c, phys, valid):
    """A zero-length resource suppresses every byte, including the scales."""
    lane, a = c["lane"], c["args"]
    ln, g = lane & 15, (lane >> 4) & 3
    address = a["ik_cache"] + fx.Int64(phys) * a["ik_cs"]
    extent = valid.select(fx.Int32(IK_SCALES + 256), fx.Int32(0))
    r = rsrc(address, fx.Int64(extent))
    sc = bo.buffer_load(
        r, IK_SCALES // 4 + g * 16 + ln, vec_width=1, dtype=T.i32, cache_modifier=CM_DEV
    )
    keys = [
        bo.buffer_load(
            r,
            g * 256 + ln * 4 + nt * 64,
            vec_width=4,
            dtype=T.i32,
            cache_modifier=CM_DEV,
        )
        for nt in range(4)
    ]
    return keys + [sc]


@traced
def score_stage(
    c, score_logits, score_table, score_end, score_last, score_row, score_pitch
):
    """A wave owns one row across a strided subset of logical pages at DCP1."""
    lane, tid, a = c["lane"], c["tid"], c["args"]
    ln, g = lane & 15, (lane >> 4) & 3
    j = uniform(c["bid"] * WAVES + c["wave"])
    parts = c["score_ctas"] * WAVES
    n = uniform(fx.min(fx.max(ld_i32(score_end, 0), fx.Int32(0)), score_pitch))
    pages = (n + IK_PAGE - 1) // IK_PAGE
    table = rsrc(score_table)
    paired = c.get("pair_iq", False)
    if const_expr(paired):
        phys = score_pages(c, j, pages, score_table, score_last)
        # Eight lanes check all eight writes, including invalid slots and
        # earlier logical pages aliased to a physical page being updated.
        slot = ld_i32(a["islots"], (lane & 7) * 2)
        busy = [ballot((slot >= 0) & ((slot >> 6) == phys[k])) for k in range(4)]
        eager = [
            score_fetch(c, phys[k], (j + k * parts < pages) & (busy[k] == 0))
            for k in range(4)
        ]

    # Each publishing CTA has completed its Q bytes and scales. This includes
    # the eight cache writers and both head-weight writers. Polling uses the
    # same fail-stop deadline as the surrounding 256-CTA D1a kernel.
    if tid < BLOCKS:
        c["poll"]([(c["idr"], tid, 1)])
    gpu.barrier()
    if j < pages:
        q = [
            fx.Vector(
                bo.buffer_load(
                    rsrc(a["iq_pay"]),
                    ((score_row * IVN + 16 * mi + ln) * 64 + 16 * g) // 4,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            for mi in range(2)
        ]
        qs = fx.Int32(
            bo.buffer_load(
                rsrc(a["iq_sc"]),
                (score_row * 4 + g) * 16 + ln,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        wt = [
            fx.Vector(
                bo.buffer_load(
                    rsrc(a["iw_out"]),
                    score_row * IVN + 16 * mi + 4 * g,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            ).bitcast(fx.Float32)
            for mi in range(2)
        ]
        out = rsrc(score_logits, fx.Int64(n * 4))
        if const_expr(paired):
            for k in range_constexpr(4):
                page = j + k * parts
                if page < pages:
                    if busy[k] != 0:
                        late = score_fetch(c, phys[k], page < pages)
                        score_tile(c, page, late, q, qs, wt, out)
                    else:
                        score_tile(c, page, eager[k], q, qs, wt, out)
        chunks = (pages - j + 4 * parts - 1) // (4 * parts)
        for it in range(1 if paired else 0, fx.Int32(chunks), 1):
            p = j + (4 * parts) * fx.Int32(it)
            keys = [
                score_load(c, p + k * parts, score_last, table, pages) for k in range(4)
            ]
            score_tile(c, p, keys[0], q, qs, wt, out)
            for k in range_constexpr(1, 4):
                if p + k * parts < pages:
                    score_tile(c, p + k * parts, keys[k], q, qs, wt, out)


# ---------------------------------------------------------------- exit scoring
# K31_EXIT_SCORE_FAST: the shared, paired C1 exit's index scoring with
# (pro) the prologue loads (context length, five page-table entries, islot
# word) issued before the projections; (kx) each wave's first KX_EAGER eager
# pages issued at its role's key point inside the projections (after its GEMV /
# norm / IDR publish and stage weights) and pages KX_EAGER..3 at score entry,
# every role scoring after its last stage; (lt) the fifth page's keys fetched
# right after the q loads. Every score value, position and selection is
# unchanged: the same per-page arithmetic and stores.
KX_EAGER = 2
KX_PAGES = 5
# K31_INDEX_NT (with K31_EXIT_SCORE_FAST): index-K pages this launch
# does not write load with the streaming hint at the same device scope
# (sc1 nt: no MALL allocation, evict-first in L2); a busy page (the step's
# new keys, islot match) keeps CM_DEV. Same bytes, values and stores.
IK_NT = CM_NT | CM_DEV


def _ik_fetch_cm(c, phys, valid, cm):
    """score_fetch with cache policy ``cm``."""
    lane, a = c["lane"], c["args"]
    ln, g = lane & 15, (lane >> 4) & 3
    address = a["ik_cache"] + fx.Int64(phys) * a["ik_cs"]
    extent = valid.select(fx.Int32(IK_SCALES + 256), fx.Int32(0))
    r = rsrc(address, fx.Int64(extent))
    sc = bo.buffer_load(
        r, IK_SCALES // 4 + g * 16 + ln, vec_width=1, dtype=T.i32, cache_modifier=cm
    )
    keys = [
        bo.buffer_load(
            r,
            g * 256 + ln * 4 + nt * 64,
            vec_width=4,
            dtype=T.i32,
            cache_modifier=cm,
        )
        for nt in range(4)
    ]
    return keys + [sc]


def _ik_fetch(c, phys, valid, nt, busy=None):
    """One page's keys + scales: stock score_fetch unless ``nt``. With ``nt``
    and ``busy`` None, ``valid`` already excludes a busy page (IK_NT);
    otherwise an IK_NT load gated on busy == 0 and a CM_DEV load gated on
    busy != 0 (exactly one is non-empty), OR-ed."""
    if not nt:
        return score_fetch(c, phys, valid)
    if busy is None:
        return _ik_fetch_cm(c, phys, valid, IK_NT)
    x = _ik_fetch_cm(c, phys, valid & (busy == 0), IK_NT)
    y = _ik_fetch_cm(c, phys, valid & (busy != 0), CM_DEV)
    return [fx.Vector(x[k]) | fx.Vector(y[k]) for k in range(4)] + [
        fx.Int32(x[4]) | fx.Int32(y[4])
    ]


def _ik_load(c, p, last, table, pages, nt, slot):
    """score_load; with ``nt`` the page's busy mask selects the policy."""
    if not nt:
        return score_load(c, p, last, table, pages)
    page = fx.Int32(
        bo.buffer_load(
            table, fx.min(p, pages - 1), vec_width=1, dtype=T.i32, is_scalar=True
        )
    )
    phys = fx.min(fx.max(uniform(page), fx.Int32(0)), last)
    busy = ballot((slot >= 0) & ((slot >> 6) == phys))
    return _ik_fetch(c, phys, p < pages, nt, busy)


def score_prologue(c, score_table, score_end, score_pitch):
    """The score prologue's loads, issued early: table entries j + parts k
    (k < KX_PAGES), the index clamped to the table's last entry
    (score_logits.numel() == 64 * score_table.numel()); entries at or past the
    context are masked by the fetch as in stock."""
    lane, a = c["lane"], c["args"]
    j = uniform(c["bid"] * WAVES + c["wave"])
    parts = c["score_ctas"] * WAVES
    last_entry = score_pitch // IK_PAGE - 1
    return {
        "n": ld_i32(score_end, 0),
        "tab": [
            ld_i32(score_table, fx.min(j + k * parts, last_entry))
            for k in range(KX_PAGES)
        ],
        "slot": ld_i32(a["islots"], (lane & 7) * 2),
    }


def _score_head(c, score_last, score_pitch):
    """n, pages, the wave's first KX_PAGES physical pages and busy masks."""
    j = uniform(c["bid"] * WAVES + c["wave"])
    parts = c["score_ctas"] * WAVES
    pre = c["score_pre"]
    n = uniform(fx.min(fx.max(pre["n"], fx.Int32(0)), score_pitch))
    pages = (n + IK_PAGE - 1) // IK_PAGE
    phys = [
        fx.min(fx.max(uniform(pre["tab"][k]), fx.Int32(0)), score_last)
        for k in range(KX_PAGES)
    ]
    slot = pre["slot"]
    busy = [ballot((slot >= 0) & ((slot >> 6) == phys[k])) for k in range(KX_PAGES)]
    return j, parts, n, pages, phys, busy


@traced
def _score_finish(c, score_logits, score_table, score_last, score_row, head, eager):
    """score_stage after the eager issue: the remaining eager pages, IDR poll,
    barrier, q and the tiles (per-page arithmetic and store score_tile's)."""
    lane, tid, a = c["lane"], c["tid"], c["args"]
    ln, g = lane & 15, (lane >> 4) & 3
    j, parts, n, pages, phys, busy = head
    nt = c.get("index_nt", 0)
    slot = c["score_pre"]["slot"]
    # Pages len(eager) .. 3 are fetched here, before the IDR poll.
    eager = list(eager)
    for k in range_constexpr(len(eager), 4):
        eager.append(
            _ik_fetch(c, phys[k], (j + k * parts < pages) & (busy[k] == 0), nt)
        )
    nfe = len(eager)
    table = rsrc(score_table)
    if tid < BLOCKS:
        c["poll"]([(c["idr"], tid, 1)])
    gpu.barrier()
    if j < pages:
        q = [
            fx.Vector(
                bo.buffer_load(
                    rsrc(a["iq_pay"]),
                    ((score_row * IVN + 16 * mi + ln) * 64 + 16 * g) // 4,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            for mi in range(2)
        ]
        qs = fx.Int32(
            bo.buffer_load(
                rsrc(a["iq_sc"]),
                (score_row * 4 + g) * 16 + ln,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        wt = [
            fx.Vector(
                bo.buffer_load(
                    rsrc(a["iw_out"]),
                    score_row * IVN + 16 * mi + 4 * g,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            ).bitcast(fx.Float32)
            for mi in range(2)
        ]
        out = rsrc(score_logits, fx.Int64(n * 4))
        # Past IDR every page is final (no busy re-fetch needed).
        p4 = j + 4 * parts
        fifth = _ik_fetch(c, phys[4], p4 < pages, nt, busy[4])
        for k in range_constexpr(nfe):
            page = j + k * parts
            if page < pages:
                if busy[k] != 0:
                    late = score_fetch(c, phys[k], page < pages)
                    score_tile(c, page, late, q, qs, wt, out)
                else:
                    score_tile(c, page, eager[k], q, qs, wt, out)
        if p4 < pages:
            score_tile(c, p4, fifth, q, qs, wt, out)
        rest = fx.max(pages - j - KX_PAGES * parts, fx.Int32(0))
        chunks = (rest + 4 * parts - 1) // (4 * parts)
        for it in range(0, fx.Int32(chunks), 1):
            p = j + KX_PAGES * parts + (4 * parts) * fx.Int32(it)
            keys = [
                _ik_load(c, p + k * parts, score_last, table, pages, nt, slot)
                for k in range(4)
            ]
            score_tile(c, p, keys[0], q, qs, wt, out)
            for k in range_constexpr(1, 4):
                if p + k * parts < pages:
                    score_tile(c, p + k * parts, keys[k], q, qs, wt, out)


def _kx_score(c, sargs, run_stages):
    """The first KX_EAGER eager pages, the role's stages, then the rest of the
    score stage (remaining eager pages, IDR, q, tiles)."""
    score_logits, score_table, score_end, score_last, score_row, score_pitch = sargs
    head = _score_head(c, score_last, score_pitch)
    j, parts, n, pages, phys, busy = head
    nt = c.get("index_nt", 0)
    eager = [
        _ik_fetch(c, phys[k], (j + k * parts < pages) & (busy[k] == 0), nt)
        for k in range(KX_EAGER)
    ]
    run_stages()
    _score_finish(c, score_logits, score_table, score_last, score_row, head, eager)


@traced
def _kx_iq(c, rank, sargs):
    """CTAs 0..63: (56..63: their fused_qkv_a task), wq loads, keys, paired_iq."""
    bid = c["bid"]
    if (bid >= NA) & (bid < NA + 17):
        task = shared_task(bid, rank)
        if task < A_TASKS:
            gemv_tasks(c, task)
    pair = first_task(bid, 192)
    left = iq_loads(c, pair * 2)
    right = iq_loads(c, pair * 2 + 1)
    _kx_score(c, sargs, lambda: paired_iq(c, pair, left, right))


@traced
def _kx_qb(c, rank, sargs):
    """CTAs 64..191: GEMV / norm as shared_projections, IDR publish, q_b
    loads, keys, stage_qb."""
    tid, bid = c["tid"], c["bid"]
    if (bid >= NA) & (bid < NA + 17):
        task = shared_task(bid, rank)
        if task < A_TASKS:
            gemv_tasks(c, task)
    if (bid >= NA + 17) & (bid < NA + 17 + GEMV_TASKS - IK0):
        gemv_tasks(c, IK0 + bid - NA - 17)
    norm = bid - NORM_FIRST
    if (norm >= 0) & (norm < 8):
        stage_norm(c, norm)
        rearm_sent4(c["qa"], [norm * QKV_A + tid * 4])
        if tid < ROPE // 4:
            rearm_sent4(c["qa"], [norm * QKV_A + QL + KVL + tid * 4])
        if tid < IKD // 4:
            rearm_sent4(c["ikr"], [norm * IKD + tid * 4])
    publish(c["put"], c["idr"], bid, fx.Int32(1), tid == 0)
    qid = shared_qb_worker(bid)
    qbo = qb_loads(c, qid - QB0)
    _kx_score(c, sargs, lambda: stage_qb(c, qid - QB0, qbo))


@traced
def _kx_qbiq(c, rank, sargs):
    """CTAs 192..207: q_b + wq loads, keys, stage_qb, paired_iq."""
    bid = c["bid"]
    pair = first_task(bid, 192)
    qbo = qb_loads(c, bid - QB0)
    left = iq_loads(c, pair * 2)
    right = iq_loads(c, pair * 2 + 1)

    def stages():
        stage_qb(c, bid - QB0, qbo)
        paired_iq(c, pair, left, right, lds_qc=True)

    _kx_score(c, sargs, stages)


@traced
def _kx_uk(c, rank, sargs):
    """CTAs 208..255: wq + W_UK loads, keys, paired_iq, stage_uk."""
    bid = c["bid"]
    pair = first_task(bid, 192)
    left = iq_loads(c, pair * 2)
    right = iq_loads(c, pair * 2 + 1)
    ws = uk_loads(c, bid - UK0)

    def stages():
        paired_iq(c, pair, left, right)
        stage_uk(c, bid - UK0, ws)

    _kx_score(c, sargs, stages)


@traced
def shared_projections_kx(c, rank, sargs):
    """``shared_projections`` + ``score_stage`` (paired, native X) with the
    K31_EXIT_SCORE_FAST schedule: one call per role group, the same stage
    order as shared_projections, the score stage after each role's last stage.
    ``c["score_pre"]`` holds ``score_prologue``'s loads."""
    assert c.get("native_x", False) and c.get("pair_iq", False)
    bid = c["bid"]
    if bid < QB0:
        _kx_iq(c, rank, sargs)
    else:
        if bid < 192:
            _kx_qb(c, rank, sargs)
        else:
            if bid < UK0:
                _kx_qbiq(c, rank, sargs)
            else:
                _kx_uk(c, rank, sargs)


# ---------------------------------------------------------------- W_UK (bf16)
def uk_loads(c, task):
    """This lane's W_UK_T words of task ``task`` (they need no hand-off)."""
    lane, wave = c["lane"], c["wave"]
    a = c["args"]
    h = task // UK_Q
    n0 = (task % UK_Q) * 128
    wbase = h * a["uk_sh"] + n0 + 2 * lane
    ws = []
    for i in range_constexpr(UK_KW):
        k = wave * UK_KW + i
        ws.append(
            fx.Int32(
                bo.buffer_load(
                    rsrc(a["w_uk"]),
                    (wbase + k * a["uk_sk"]) // 2,
                    vec_width=1,
                    dtype=T.i32,
                )
            )
        )
    return ws


def uk_tpad(s):
    """(OPT_UKV) LDS q_nope's token stride: S up to a multiple of 4."""
    return (s + 3) // 4 * 4


@traced
def stage_uk(c, task, ws=None):
    """Head h = task / 4, latent columns 128 (task % 4) ..: q_nope [S, 128]
    (QN) -> LDS f32; wave w sums nope rows 16 w .. of W_UK_T (bf16, latent
    contiguous) a lane two columns; the waves' partials summed in order ->
    ``q_out`` bf16. ``ws``: ``uk_loads``' words, issued earlier. OPT_UKV:
    q_nope k-major in LDS (four tokens a load)."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    a = c["args"]
    h = task // UK_Q
    n0 = (task % UK_Q) * 128
    ql, pl = c["ukq"], c["ukp"]
    ukv = c["opt"] & OPT_UKV
    sp = uk_tpad(s)
    if const_expr(ws is None):
        ws = uk_loads(c, task)
    n_items = s * NOPE // 2
    rounds = (n_items + THREADS - 1) // THREADS
    idx = [fx.min(tid + THREADS * r, n_items - 1) for r in range(rounds)]
    got = c["poll"](
        [
            (c["qn"], ((e // (NOPE // 2)) * NH + h) * (NOPE // 2) + e % (NOPE // 2), 1)
            for e in idx
        ]
    )
    for r in range_constexpr(rounds):
        e = idx[r]
        if const_expr(ukv):
            k2 = 2 * (e % (NOPE // 2))
            at0 = ql + (k2 * sp + e // (NOPE // 2))
            at1 = at0 + sp
        else:
            at0 = ql + 2 * e
            at1 = at0 + 1
        if tid + THREADS * r < n_items:
            fx.ptr_store(bf_lo(got[r][0]), at0)
            fx.ptr_store(bf_hi(got[r][0]), at1)
    gpu.barrier()
    ukp = c["opt"] & OPT_UKP
    acc = [[fx.Float32(0.0), fx.Float32(0.0)] for _ in range(s)]
    acc2 = []
    if const_expr(ukp):
        acc2 = [fx.Vector.filled(2, 0.0, fx.Float32) for _ in range(s)]
    for i in range_constexpr(UK_KW):
        k = wave * UK_KW + i
        w0, w1 = bf_lo(ws[i]), bf_hi(ws[i])
        if const_expr(ukp):
            w2 = fx.Vector.from_elements([w0, w1], fx.Float32)
        if const_expr(ukv):
            qs = []
            for t4 in range_constexpr(sp // 4):
                v4 = fx.Vector(
                    fx.ptr_load(
                        ql + (k * sp + 4 * t4),
                        result_type=fx.Vector.make_type(4, fx.Float32),
                    )
                )
                qs += [v4[j] for j in range(4)]
        for t in range_constexpr(s):
            if const_expr(ukv):  # noqa: SIM108 - compile-time guard
                qv = qs[t]
            else:
                qv = fx.ptr_load(ql + (t * NOPE + k))
            if const_expr(ukp):
                q2 = fx.Vector.from_elements([qv, qv], fx.Float32)
                acc2[t] = fx.Vector(fmath.fma(q2, w2, acc2[t]))
            else:
                acc[t][0] = acc[t][0] + qv * w0
                acc[t][1] = acc[t][1] + qv * w1
    for t in range_constexpr(s):
        if const_expr(ukp):
            pv = acc2[t]
        else:
            pv = fx.Vector.from_elements([acc[t][0], acc[t][1]], fx.Float32)
        fx.ptr_store(pv, pl + ((wave * s + t) * 128 + 2 * lane))
    gpu.barrier()
    n_out = s * 64
    for r in range_constexpr((n_out + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * r, n_out - 1)
        t = e // 64
        p = e % 64
        o0 = fx.Float32(0.0)
        o1 = fx.Float32(0.0)
        for wv in range_constexpr(WAVES):
            at = (wv * s + t) * 128 + 2 * p
            o0 = o0 + fx.ptr_load(pl + at)
            o1 = o1 + fx.ptr_load(pl + at + 1)
        if tid + THREADS * r < n_out:
            bo.buffer_store(
                bf16_pair(o0, o1),
                rsrc(a["q_out"]),
                ((t * NH + h) * ENTRY + n0 + 2 * p) // 2,
            )
    gpu.barrier()


# ---------------------------------------------------------------- kernel
_BUILDS: dict = {}


# Eight tokens. Each pair of BF16 outputs travels with a 32-bit tag.
# Keep the local index key at the same scope for stage_norm's combined poll.
SHARE_IKR = 8 * QKV_A * 4
SHARE_BYTES = SHARE_IKR + 8 * IKD * 4
SHARE_LAYERS = range(7, 92, 4)


def shared_task(bid, rank):
    return (bid - NA) * 8 + rank


# First idle CTA after the shared projection workers. Move all eight
# normalizations here, off the critical path of the preceding AttnRes.
NORM_FIRST = NA + 17 + GEMV_TASKS - IK0


def shared_qb_worker(bid):
    """Give the eight norm CTAs RoPE tasks that do not feed W_UK."""

    def choose(pred, yes, no):
        if isinstance(pred, bool):
            return yes if pred else no
        return pred.select(yes, no)

    # Swap 168 with 179 and 169..171 with 184..186.
    return choose(
        bid == 168,
        bid + 11,
        choose(
            bid == 179,
            bid - 11,
            choose(
                (bid >= 169) & (bid < 172),
                bid + 15,
                choose((bid >= 184) & (bid < 187), bid - 15, bid),
            ),
        ),
    )


@traced
def shared_projections(c, rank):
    """One complete 16-row QKV_A task per worker and no cross-rank sums."""
    tid, bid = c["tid"], c["bid"]
    # 132 tasks interleaved over eight ranks. All other projections stay
    # local. The remaining 106 front tasks fit without a second GEMV round.
    if (bid >= NA) & (bid < NA + 17):
        task = shared_task(bid, rank)
        if task < A_TASKS:
            gemv_tasks(c, task)
    if (bid >= NA + 17) & (bid < NA + 17 + GEMV_TASKS - IK0):
        gemv_tasks(c, IK0 + bid - NA - 17)
    native = c.get("native_x", False)
    norm = bid - NORM_FIRST if native else bid
    owns_norm = ((norm >= 0) & (norm < 8)) if native else bid < 8
    if owns_norm:
        stage_norm(c, norm)
        # Only this CTA reads the token. The poll precedes block_sum2's
        # barriers, including lanes that reuse the RoPE or index key words.
        # Clear every tag even if a graph later skips a full epoch cycle.
        rearm_sent4(c["qa"], [norm * QKV_A + tid * 4])
        if tid < ROPE // 4:
            rearm_sent4(c["qa"], [norm * QKV_A + QL + KVL + tid * 4])
        if tid < IKD // 4:
            rearm_sent4(c["ikr"], [norm * IKD + tid * 4])
    # Pairs 0..127 on 192..255 and 0..63. Only the first 16 share Q_B,
    # avoiding the busy front workers. Every CTA publishes IDR once.
    pair = first_task(bid, 192)
    if (bid >= 192) & (bid < UK0):
        qbo = qb_loads(c, bid - QB0)
        left = iq_loads(c, pair * 2)
        right = iq_loads(c, pair * 2 + 1)
        stage_qb(c, bid - QB0, qbo)
        paired_iq(c, pair, left, right, lds_qc=True)
    if bid < QB0:
        paired_iq(c, pair, iq_loads(c, pair * 2), iq_loads(c, pair * 2 + 1))
    if bid >= UK0:
        left = iq_loads(c, pair * 2)
        right = iq_loads(c, pair * 2 + 1)
        ws = uk_loads(c, bid - UK0)
        paired_iq(c, pair, left, right)
        stage_uk(c, bid - UK0, ws)
    if (bid >= QB0) & (bid < 192):
        publish(c["put"], c["idr"], bid, fx.Int32(1), tid == 0)
        qid = shared_qb_worker(bid) if native else bid
        stage_qb(c, qid - QB0, qb_loads(c, qid - QB0))


@traced
def projections(
    c, key, score_logits, score_table, score_end, score_last, score_row, score_pitch
):
    tid, bid = c["tid"], c["bid"]
    s, on, tls = c["S"], c["on"], c["tls"]
    iq_task = first_task(bid, IQ0)  # one a CTA
    if bid < NA:
        if (bid >= XA0) & (bid < XA0 + X_TASKS):
            extra_task(c, bid - XA0, proj_loads(c, GEMV_CTAS + bid - XA0))
        else:
            for t in range(first_task(bid, 0), s, BLOCKS):
                stage_norm(c, t)
            stamp(on, tls, tid, 6)
        if const_expr(key.opt & OPT_IQ):
            if const_expr(key.pair_iq):
                paired_iq(
                    c,
                    iq_task,
                    iq_loads(c, iq_task * 2),
                    iq_loads(c, iq_task * 2 + 1),
                )
            else:
                stage_iq(c, iq_task, iq_loads(c, iq_task))
            stamp(on, tls, tid, 8)
    if bid >= NA:
        gemv_tasks(c, bid - NA)
        if const_expr(key.pair_iq):
            # CTAs 208..255 and 0..79 own pairs 0..127. The first
            # 16 q_b CTAs also produce a pair on their resident QC.
            if (bid >= QB0) & (bid < QB0 + 16):
                qbo = qb_loads(c, bid - QB0)
                left = iq_loads(c, iq_task * 2)
                right = iq_loads(c, iq_task * 2 + 1)
                stage_qb(c, bid - QB0, qbo)
                paired_iq(c, iq_task, left, right, lds_qc=True)
            if (bid >= QB0 + 16) & (bid < UK0):
                # The head weights are produced by CTAs 196 and 197.
                # Their publication must still precede all page scoring.
                publish(c["put"], c["idr"], bid, fx.Int32(1), tid == 0)
                stage_qb(c, bid - QB0, qb_loads(c, bid - QB0))
            if bid < QB0:
                paired_iq(
                    c,
                    iq_task,
                    iq_loads(c, iq_task * 2),
                    iq_loads(c, iq_task * 2 + 1),
                )
            if bid >= UK0:
                left = iq_loads(c, iq_task * 2)
                right = iq_loads(c, iq_task * 2 + 1)
                ws = uk_loads(c, bid - UK0)
                paired_iq(c, iq_task, left, right)
                stage_uk(c, bid - UK0, ws)
        else:
            if const_expr(key.opt & OPT_IQ):
                if (bid >= QB0) & (bid < UK0):
                    qbo = qb_loads(c, bid - QB0)
                    iqo = iq_loads(c, iq_task)
                    stage_qb(c, bid - QB0, qbo)
                    stamp(on, tls, tid, 7)
                    stage_iq(c, iq_task, iqo, lds_qc=True)
                    stamp(on, tls, tid, 8)
                if bid < QB0:
                    stage_iq(c, iq_task, iq_loads(c, iq_task))
                    stamp(on, tls, tid, 8)
                if bid >= UK0:
                    iqo = iq_loads(c, iq_task)
                    ws = uk_loads(c, bid - UK0)
                    stage_iq(c, iq_task, iqo)
                    stamp(on, tls, tid, 8)
                    stage_uk(c, bid - UK0, ws)
            else:
                if (bid >= QB0) & (bid < UK0):
                    stage_qb(c, bid - QB0, qb_loads(c, bid - QB0))
                    stamp(on, tls, tid, 7)
    if const_expr(not key.opt & OPT_IQ):
        stage_iq(c, iq_task, iq_loads(c, iq_task))
        stamp(on, tls, tid, 8)
        if bid >= UK0:
            stage_uk(c, bid - UK0)
    if const_expr(key.score_ctas):  # noqa: SIM102
        if bid < key.score_ctas:
            score_stage(
                c,
                score_logits,
                score_table,
                score_end,
                score_last,
                score_row,
                score_pitch,
            )
    stamp(on, tls, tid, 9)


def build(key: DsaPreBuild):
    if key in _BUILDS:
        return _BUILDS[key]
    s = key.tokens
    ns = key.nblocks + 1
    lay = scratch_layout(key)
    xrow = HIDDEN + LDS_PAD
    assert 1 <= s <= 16 and key.nblocks >= 1
    if key.pair_iq:
        assert key.score_ctas == BLOCKS
    if key.score_ctas:
        assert (
            key.score_ctas == BLOCKS
            and s == 8
            and key.delta
            and key.idx
            and key.opt == 253
            and key.tiled
            and not key.dump
            and not key.timeline
        )
    token = bool(key.opt & OPT_TOKEN) and s == 8

    @fx.struct
    class AttnLds:
        vals: fx.Array[fx.Float32, vals_words(s, ns), 16]

    @fx.struct
    class GemvLds:
        xl: fx.Array[fx.Int32, max(min(s, XT) * xrow, 16 * QCROW) // 2, 16]

    @fx.struct
    class UkLds:
        q: fx.Array[fx.Float32, (uk_tpad(s) if key.opt & OPT_UKV else s) * NOPE, 16]
        p: fx.Array[fx.Float32, WAVES * s * 128, 16]

    @fx.union
    class RoleLds:
        attn: AttnLds
        gemv: GemvLds
        uk: UkLds

    @fx.struct
    class Smem:
        red: fx.Array[fx.Float32, WAVES * 64 * 4, 16]
        tls: fx.Array[fx.Int64, TL_POINTS, 16]

    keyed = key_tuple(key, _SOURCES)
    name = (
        f"k3_mono_dsa_pre_sc{key.score_ctas}_s{s}_nb{key.nblocks}_d{int(key.delta)}"
        f"{'_tile' if key.tiled else ''}{'_pairiq' if key.pair_iq else ''}"
        f"_t{int(key.timeline)}{'_dump' if key.dump else ''}"
        f"{'_idx' if key.idx else ''}{f'_o{key.opt}' if key.opt else ''}"
    )

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def dsa_pre(
        prefix: Int64,
        delta: Int64,
        blocks: Int64,
        blk_sm: Int32,
        blk_sr: Int32,
        ares_nw: Int64,
        ares_qk: Int64,
        in_nw: Int64,
        w_qkv: Int64,
        w_g: Int64,
        w_ik: Int64,
        w_iv: Int64,
        q_nw: Int64,
        kv_nw: Int64,
        ik_nw: Int64,
        ik_nb: Int64,
        w_qb: Int64,
        w_iq: Int64,
        w_uk: Int64,
        uk_sh: Int32,
        uk_sk: Int32,
        kv_cache: Int64,
        kv_sb: Int64,
        kv_ss: Int32,
        kv_bs: Int32,
        slots: Int64,
        gate_out: Int64,
        q_out: Int64,
        iq_out: Int64,
        ik_out: Int64,
        iv_out: Int64,
        ik_cache: Int64,
        ik_cs: Int64,
        islots: Int64,
        topk: Int64,
        iq_pay: Int64,
        iq_sc: Int64,
        iw_out: Int64,
        scratch: Int64,
        layer: Int32,
        epoch: Int64,
        health: Int64,
        alarm: Int64,
        tl: Int64,
        score_logits: Int64,
        score_table: Int64,
        score_end: Int64,
        score_last: Int32,
        score_row: Int32,
        score_pitch: Int32,
    ):
        _ = keyed
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        alloc = fx.SharedAllocator()
        lds = alloc.allocate(Smem).peek()
        role = alloc.allocate(RoleLds)
        al, gl, ul = role.attn.peek(), role.gemv.peek(), role.uk.peek()
        mb = Mailbox(step_tag(epoch, layer) - 1, health, alarm, region_ids(REGIONS))
        c = {
            "S": s,
            "NS": ns,
            "NB": key.nblocks,
            "tid": tid,
            "bid": bid,
            "lane": tid % 64,
            "wave": tid // 64,
            "delta": key.delta,
            "eps": key.eps,
            "out_eps": key.out_eps,
            "q_eps": key.q_eps,
            "kv_eps": key.kv_eps,
            "k_eps": key.k_eps,
            "dump": key.dump,
            "idx": key.idx,
            "iw_scale": key.iw_scale,
            "score_ctas": key.score_ctas,
            "pair_iq": key.pair_iq,
            # Same-grid consumers can run on a different XCD. The writer
            # must use device scope as well as draining before publication.
            "score_cm": CM_DEV if key.score_ctas else 0,
            "tiled": key.tiled,
            "opt": key.opt,
            "ar_tok": 3 if token else 0,
            "ar_pre": bool(key.opt & OPT_SLICE),
            "tk_own": True,
            "vals_all": vals_all(s, ns),
            "put": mb.put,
            "put_bf": mb.put_bf,
            "put_words": mb.put_words,
            "poll": mb.poll,
            "red": lds.red.ptr,
            "vals": al.vals.ptr,
            "xl": gl.xl.ptr,
            "ukq": ul.q.ptr,
            "ukp": ul.p.ptr,
            "xbuf": scratch + fx.Int64(lay["x"][0]),
            "qc": scratch + fx.Int64(lay["qc"][0]),
            "kvn": scratch + fx.Int64(lay["kvn"][0]),
            "args": {
                "prefix": prefix,
                "delta": delta,
                "blocks": blocks,
                "blk_sm": blk_sm,
                "blk_sr": blk_sr,
                "ares_nw": ares_nw,
                "ares_qk": ares_qk,
                "in_nw": in_nw,
                "w_qkv": w_qkv,
                "w_g": w_g,
                "w_ik": w_ik,
                "w_iv": w_iv,
                "q_nw": q_nw,
                "kv_nw": kv_nw,
                "ik_nw": ik_nw,
                "ik_nb": ik_nb,
                "w_qb": w_qb,
                "w_iq": w_iq,
                "w_uk": w_uk,
                "uk_sh": uk_sh,
                "uk_sk": uk_sk,
                "kv_cache": kv_cache,
                "kv_sb": kv_sb,
                "kv_ss": kv_ss,
                "kv_bs": kv_bs,
                "slots": slots,
                "gate_out": gate_out,
                "q_out": q_out,
                "iq_out": iq_out,
                "ik_out": ik_out,
                "iv_out": iv_out,
                "ik_cache": ik_cache,
                "ik_cs": ik_cs,
                "islots": islots,
                "topk": topk,
                "iq_pay": iq_pay,
                "iq_sc": iq_sc,
                "iw_out": iw_out,
            },
        }
        for region in REGIONS:
            c[region] = sreg(scratch, lay[region][0], region)
        on, tls = key.timeline, lds.tls.ptr
        c["on"], c["tls"] = on, tls
        stamp_begin(on, tls, tid, TL_POINTS)
        if bid < NA:
            if const_expr(token):
                kda.tok_stages(c, bid)
            else:
                if const_expr(key.opt & OPT_SLICE):
                    stage_slice_pre(c, bid, slice_loads(c, bid))
                else:
                    stage_slice(c, bid)
                stamp(on, tls, tid, 1)
                stage_gates(c, bid)
                stamp(on, tls, tid, 2)
                stage_mix(c, bid)
                stamp(on, tls, tid, 3)
        projections(
            c,
            key,
            score_logits,
            score_table,
            score_end,
            score_last,
            score_row,
            score_pitch,
        )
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
        w_qkv: Int64,
        w_g: Int64,
        w_ik: Int64,
        w_iv: Int64,
        q_nw: Int64,
        kv_nw: Int64,
        ik_nw: Int64,
        ik_nb: Int64,
        w_qb: Int64,
        w_iq: Int64,
        w_uk: Int64,
        uk_sh: Int32,
        uk_sk: Int32,
        kv_cache: Int64,
        kv_sb: Int64,
        kv_ss: Int32,
        kv_bs: Int32,
        slots: Int64,
        gate_out: Int64,
        q_out: Int64,
        iq_out: Int64,
        ik_out: Int64,
        iv_out: Int64,
        ik_cache: Int64,
        ik_cs: Int64,
        islots: Int64,
        topk: Int64,
        iq_pay: Int64,
        iq_sc: Int64,
        iw_out: Int64,
        scratch: Int64,
        layer: Int32,
        epoch: Int64,
        health: Int64,
        alarm: Int64,
        tl: Int64,
        score_logits: Int64,
        score_table: Int64,
        score_end: Int64,
        score_last: Int32,
        score_row: Int32,
        score_pitch: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        dsa_pre(
            prefix,
            delta,
            blocks,
            blk_sm,
            blk_sr,
            ares_nw,
            ares_qk,
            in_nw,
            w_qkv,
            w_g,
            w_ik,
            w_iv,
            q_nw,
            kv_nw,
            ik_nw,
            ik_nb,
            w_qb,
            w_iq,
            w_uk,
            uk_sh,
            uk_sk,
            kv_cache,
            kv_sb,
            kv_ss,
            kv_bs,
            slots,
            gate_out,
            q_out,
            iq_out,
            ik_out,
            iv_out,
            ik_cache,
            ik_cs,
            islots,
            topk,
            iq_pay,
            iq_sc,
            iw_out,
            scratch,
            layer,
            epoch,
            health,
            alarm,
            tl,
            score_logits,
            score_table,
            score_end,
            score_last,
            score_row,
            score_pitch,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    ABI.check(dsa_pre, launch)
    _BUILDS[key] = launch
    return launch


def ptr(t):
    return 0 if t is None else t.data_ptr()


def idx_reasons(ik_cache, islots, topk, s=None) -> list[str]:
    """Why D1a cannot run the indexer's prep into these (empty: it can)."""
    bad = []
    if (
        ik_cache is None
        or ik_cache.dtype != torch.uint8
        or ik_cache.dim() != 3
        or tuple(ik_cache.shape[1:]) != (IK_PAGE, 68)
        or ik_cache.stride()[1:] != (68, 1)
        or ik_cache.stride(0) < IK_PAGE * 68
        or ik_cache.data_ptr() % 4
    ):
        bad.append(f"an indexer cache not MXFP4 [pages, 64, 68]: {_desc(ik_cache)}")
    if (
        islots is None
        or islots.dtype != torch.int64
        or islots.stride(-1) != 1
        or (s is not None and islots.numel() < s)
    ):
        bad.append(f"indexer slots not dense int64, one a token: {_desc(islots)}")
    if (
        topk is None
        or topk.dtype != torch.int32
        or topk.dim() != 2
        or topk.stride() != (TOPK, 1)
        or (s is not None and topk.size(0) < s)
    ):
        bad.append(f"top-k rows not dense int32 [.., 2048]: {_desc(topk)}")
    return bad


def _desc(t) -> str:
    return "(none)" if t is None else f"{tuple(t.shape)} {t.dtype} {t.stride()}"


def check_inputs(**t) -> list[str]:
    """Why these tensors cannot feed ``dsa_pre`` (empty: they can)."""
    bad = []
    for name in ("w_qkv", "w_g", "w_ik", "w_iv", "w_qb", "w_iq"):
        w = t[name]
        if w.dtype != torch.bfloat16 or not w.is_contiguous():
            bad.append(f"{name} {w.dtype} not dense bf16")
    shapes = dict(
        w_qkv=(QKV_A, HIDDEN), w_g=(GROWS, HIDDEN), w_ik=(IKD, HIDDEN),
        w_iv=(IVN, HIDDEN), w_qb=(NH * QHD, QL), w_iq=(IQN, QL),
    )  # fmt: skip
    for name, shape in shapes.items():
        if tuple(t[name].shape) != shape:
            bad.append(f"{name} {tuple(t[name].shape)} != {shape}")
    uk = t["w_uk"]
    if (
        uk.dtype != torch.bfloat16
        or tuple(uk.shape) != (NH, NOPE, KVL)
        or uk.stride(-1) != 1
        or uk.stride(0) % 2
        or uk.stride(1) % 2
    ):
        bad.append(f"W_UK_T {tuple(uk.shape)} {uk.dtype} {uk.stride()}")
    for name in ("ik_nw", "ik_nb"):
        if t[name].dtype != torch.bfloat16 or t[name].numel() != IKD:
            bad.append(f"{name} {t[name].dtype} {tuple(t[name].shape)}")
    kv = t["kv_cache"]
    if kv.element_size() != 1 or kv.size(-1) != REC or kv.stride(-1) != 1:
        bad.append(f"a KV cache {tuple(kv.shape)} {kv.dtype} not fp8_ds_mla rows")
    elif kv.stride(1) % 4 or kv.stride(0) % 4 or kv.data_ptr() % 4:
        bad.append(f"KV cache strides {kv.stride()} not word aligned")
    return bad


def dsa_pre(
    key: DsaPreBuild,
    *,
    prefix,
    delta,
    blocks,
    ares_nw,
    ares_qk,
    in_nw,
    w_qkv,
    w_g,
    w_ik,
    w_iv,
    q_nw,
    kv_nw,
    ik_nw,
    ik_nb,
    w_qb,
    w_iq,
    w_uk,
    kv_cache,
    slots,
    gate_out,
    q_out,
    iq_out,
    ik_out,
    iv_out,
    scratch,
    layer,
    epoch,
    health,
    alarm,
    tl=None,
    ik_cache=None,
    islots=None,
    topk=None,
    iq_pay=None,
    iq_sc=None,
    iw_out=None,
    score_logits=None,
    score_table=None,
    score_end=None,
    score_row=0,
    emit=None,
):
    """Host launcher. ``w_uk`` vLLM's ``W_UK_T`` [12, 128, 512] bf16 (latent
    contiguous); ``kv_cache`` [blocks, block_size, 656] one-byte records;
    ``slots`` [S] int64 (-1: padding); ``q_out`` [S, 12, 576] bf16; ``gate_out``
    [S, 1536]; ``iq_out`` [S, 4096], ``ik_out`` [S, 128], ``iv_out`` [S, 32]
    bf16, all dense; ``layer`` a slot below ``kda.TAG_SLOTS``.

    ``key.idx``: ``ik_cache`` the indexer's uint8 [pages, 64, 68] sections
    (``fp4_indexer.cache_views``), ``islots`` its [S] int64 slots, ``topk`` [S,
    2048] int32 rows, ``iq_pay`` [S, 32, 64] / ``iq_sc`` [S, 1, 4, 16, 4]
    uint8 and ``iw_out`` [S, 32] f32 (the query's MXFP4 and head weights)."""
    bad = check_inputs(
        w_qkv=w_qkv, w_g=w_g, w_ik=w_ik, w_iv=w_iv, w_qb=w_qb, w_iq=w_iq,
        w_uk=w_uk, ik_nw=ik_nw, ik_nb=ik_nb, kv_cache=kv_cache,
    )  # fmt: skip
    assert not bad, bad
    s = key.tokens
    assert slots.dtype == torch.int64 and slots.size(0) == s
    for o, shape in (
        (q_out, (s, NH, ENTRY)),
        (gate_out, (s, GROWS)),
        (iq_out, (s, IQN)),
        (ik_out, (s, IKD)),
        (iv_out, (s, IVN)),
    ):
        assert o.dtype == torch.bfloat16 and o.is_contiguous(), o.dtype
        assert tuple(o.shape) == shape, (tuple(o.shape), shape)
    assert scratch.numel() >= scratch_bytes(key)
    if key.idx:
        assert idx_reasons(ik_cache, islots, topk, s) == []
        for o, shape, dt in (  # type: ignore[assignment]
            (iq_pay, (s, IVN, IKD // 2), torch.uint8),
            (iq_sc, (s, 1, 4, 16, 4), torch.uint8),
            (iw_out, (s, IVN), torch.float32),
        ):
            assert o.dtype == dt and o.is_contiguous(), o.dtype
            assert tuple(o.shape) == shape, (tuple(o.shape), shape)
    if key.score_ctas:
        assert ik_cache is not None and ik_cache.size(0) > 0
        assert score_logits.dtype == torch.float32 and score_logits.is_contiguous()
        assert score_table.ndim == score_logits.ndim == 2
        assert score_table.size(0) == score_logits.size(0) == 1
        assert score_table.device == prefix.device == score_end.device
        assert score_logits.device == prefix.device
        assert 0 < score_table.size(1) <= 16400
        assert score_table.dtype == torch.int32 and score_table.is_contiguous()
        assert score_end.dtype == torch.int32 and score_end.numel() == 1
        assert score_logits.numel() == score_table.numel() * 64
        assert 0 <= score_row < 8
    fields = (
        prefix.data_ptr(),
        ptr(delta),
        blocks.data_ptr(),
        blocks.stride(0),
        blocks.stride(1),
        ares_nw.data_ptr(),
        ares_qk.data_ptr(),
        in_nw.data_ptr(),
        w_qkv.data_ptr(),
        w_g.data_ptr(),
        w_ik.data_ptr(),
        w_iv.data_ptr(),
        q_nw.data_ptr(),
        kv_nw.data_ptr(),
        ik_nw.data_ptr(),
        ik_nb.data_ptr(),
        w_qb.data_ptr(),
        w_iq.data_ptr(),
        w_uk.data_ptr(),
        w_uk.stride(0),
        w_uk.stride(1),
        kv_cache.data_ptr(),
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.size(1),
        slots.data_ptr(),
        gate_out.data_ptr(),
        q_out.data_ptr(),
        iq_out.data_ptr(),
        ik_out.data_ptr(),
        iv_out.data_ptr(),
        ptr(ik_cache),
        0 if ik_cache is None else ik_cache.stride(0),
        ptr(islots),
        ptr(topk),
        ptr(iq_pay),
        ptr(iq_sc),
        ptr(iw_out),
        scratch.data_ptr(),
        layer,
        epoch.data_ptr(),
        health.data_ptr(),
        alarm,
        ptr(tl),
        ptr(score_logits),
        ptr(score_table),
        ptr(score_end),
        0 if ik_cache is None else ik_cache.size(0) - 1,
        score_row,
        0 if score_logits is None else score_logits.numel(),
    )
    if emit is not None:
        # A captured run supplies its own epoch, health and alarm.
        # Its FINAL feeds the slice through LDS instead of delta.
        values = dict(zip(ABI.names, fields, strict=True))
        return emit(key, [values[k] for k in EXIT_FIELDS])
    run_launch(build(key), *fields, torch.cuda.current_stream())

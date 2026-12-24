# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K2b ``moe``: one Kimi-K3 latent-MoE layer, from the MoE input row x to the
layer's output, every TP reduction inside the kernel.

One launch a layer and rank, ``BLOCKS`` x ``THREADS``, S <= 64 rows (a
spec-verify step). The original path (vLLM ROCm, see MOE_SPEC.md) replicates the
router and the latent down projection on every rank; here each rank computes
its eighth and the rows are all-gathered over the peer buffer.

    early (CTAs 0 .. 130, one task each, x from the input row; weights first):
      router  (7 x 16 rows of this rank's 112 experts): fp32 logits -> every
              rank's RLOG
      latent  (28 x 16 rows of this rank's 448): bf16 -> every rank's LAT
      sgu     (96 x 16 rows of the shared gate | up): bf16 -> SGU
    route   (S, CTAs 131 ..): sigmoid (v_rcp), + bias, top-16, the pre-bias
            sigmoids renormalized (IEEE 1 / sum) -> ROUTE (every rank alike);
            every CTA then lays out U and its pick tiles in LDS (``load_route``)
    sdown   (448 x 16 rows, K 768, CTAs 131 ..): SiTU of SGU (vLLM's kernel) ->
            bf16 -> GEMV -> bf16 partial; this rank's up columns -> SHP (plain,
            SHRDY flags), the rest -> every rank's FINAL
    ug      (pick tiles x 12, every CTA): the union U of the step's picks, a
            slot's picks in tiles of 16; an expert's 32 gate + 32 up rows against
            its tile's MXFP4 latent rows (aiter's inline quant), SiTUv2 (aiter's
            fp32 epilogue), MXFP4 -> INTER / ISC a pick
    down    (224 x 16 latent rows, every CTA): w2 of every pick tile's expert
            against its picks' INTER, bf16(w acc) folded in each token's top-k
            order with a bf16 rounding an add -> every rank's LATR
    lnorm   (28 x 128 columns): the ranks' LATR in rank order, bf16, RMSNorm
            (the fused AR + RMSNorm form) -> LN (plain, LNRDY flags)
    up      (56 x 16 rows of this rank's 896): LN GEMV + SHP -> bf16 -> every
            rank's FINAL
    reduce  (56 x 128 columns, ``reduce``): FINAL in rank order -> bf16 out

Peer regions are double-buffered by the epoch's parity.
"""

import math

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.back import (
    peer_at,
    sent_item,
    sent_ix,
    sent_on,
    sent_sum,
    two_shot,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import (
    poll_rows_to_lds,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.debug import stamp
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.mx import (
    FP4,
    UNIT_SCALE,
    fp4_tile_load,
    mfma_scaled,
    scale_index,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    CM_DEV,
    ballot,
    bf2_f32,
    bf16_pair,
    bf16_round,
    bf_hi,
    bf_lo,
    block_excl_scan,
    butterfly,
    hw_exp2,
    hw_rcp,
    hw_rsq,
    lanes_below,
    popcount,
    readlane,
    row_sum,
    rsrc,
    traced,
    uniform,
    unlikely,
    wave_sum,
    xshfl,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    k2sync,
    pair_layout,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ranks import sum_partials
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.sync import (
    poll_sent,
    publish,
    put_sent,
    rearm_sent,
    sent_word,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import gemv as gemv

REGIONS = (
    "sgu",
    "h",
    "rpart",
    "lpart",
    "route",
    "inter",
    "isc",
    "lnrdy",
    "shrdy",
    "rlog",
    "lat",
    "latq4",
    "latr",
    "final",
)


TP = 8
HIDDEN = 7168
LAT = 3584
E = 896
TOPK = 16
TOPK_BITS = TOPK.bit_length() - 1
assert 1 << TOPK_BITS == TOPK
RI = 384  # routed intermediate a rank
SI = 768  # shared intermediate a rank
ROWS = 16
LOG2E = 1.0 / math.log(2.0)
BETA, LBETA = 4.0, 25.0

R_GROUPS = E // TP // ROWS  # 7 router row groups a rank
R_PARTS = 4  # K quarters: the router is on the path to the route
L_GROUPS = LAT // TP // ROWS  # 28 latent row groups a rank
L_PARTS = 2  # K halves: the latent is on the path to ug
R_TASKS = R_GROUPS * R_PARTS  # 28
L_TASKS = L_GROUPS * L_PARTS  # 56
G_TASKS = 2 * SI // ROWS  # 96
EARLY = R_TASKS + L_TASKS + G_TASKS  # 180
LATE0 = EARLY  # route from here
H_CTA = LATE0 + 8  # the shared experts' SiTU
SPARE0 = H_CTA + 8  # 196: CTAs with no early task run the shared down first
SD_TASKS = HIDDEN // ROWS  # 448
UP_N = HIDDEN // TP  # 896 columns a rank up-projects
UP_TASKS = UP_N // ROWS  # 56
LN_TASKS = LAT // 128  # 28
LN0 = 56  # lnorm's CTAs
RED_TASKS = HIDDEN // 128  # 56
RED0 = 200
UG_GROUPS = RI // 32  # 12
W13_K = LAT  # 3584
W13_STEPS = W13_K // 128  # 28
W2_STEPS = RI // 128  # 3
DOWN_TASKS = LAT // ROWS  # 224
DOWN_BATCH = 5  # a wave's experts whose w2 is in flight together
MASK_WORDS = 2  # an expert's token bitmap in the route table
MAX_S = 32 * MASK_WORDS  # 64 rows
PTILE = 16  # picks a pick tile: the ug and down MFMAs' N
INTER_LDS_S = 16  # rows whose every pick's INTER down holds in LDS


def max_u(s):
    """The union U's slots at most: every pick distinct, at most every expert."""
    return min(E, s * TOPK)


def max_tiles(s):
    """U's pick tiles at most: a slot's partial tile each, then the whole
    tiles, never more than a tile a pick."""
    return min(s * TOPK, max_u(s) + s * TOPK // PTILE)


def inter_lds(s):
    """Down reads the picks' INTER from LDS (``load_inter``), else polls each
    pick's at its use."""
    return s <= INTER_LDS_S


def few_rows(s):
    """At most a pick tile of rows: a slot's picks fit one tile, so a slot is
    a tile and the MFMAs' columns are the tokens. The route table is then
    expert flags and each slot's top-k index a token (``kof``), and the
    latent's scale codes a word each: none of the bitmap, the pick order or
    the packed codes' atomics."""
    return s <= PTILE


def latsc_words(s):
    return s * LAT // 32 if few_rows(s) else s * LAT // 128


TL_POINTS = 8  # start, early, sdown, ug, down, lnorm, up, reduce

_STREAM = fx.Stream(None)


def peer_pairs(s):
    """One parity's peer regions, pairs: name -> count."""
    return {
        "rlog": TP * s * (E // TP),
        "lat": s * LAT // 2,
        "latq4": s * LAT // 8 + s * LAT // 32,  # ``few_rows``: fp4 words, codes
        "latr": TP * s * LAT // 2,
        "final": TP * s * HIDDEN // 2,
    }


def scratch_layout(s: int) -> dict:
    pairs = {
        "sgu": s * SI,
        "h": s * SI // 2,
        "rpart": R_GROUPS * R_PARTS * s * ROWS,
        "lpart": L_GROUPS * L_PARTS * s * ROWS,
        "route": s * 2 * TOPK,
        "inter": s * TOPK * 48,
        "isc": s * TOPK * UG_GROUPS,
        "lnrdy": s,
        "shrdy": UP_TASKS,
    }
    lay = pair_layout(pairs.items())
    end = max(o + n for o, n in lay.values())
    lay["ln"] = ((end + 15) // 16 * 16, s * LAT * 2)
    end = lay["ln"][0] + lay["ln"][1]
    lay["shp"] = ((end + 15) // 16 * 16, s * UP_N * 2)
    return lay


def f32_of(w):
    return w.bitcast(fx.Float32)


def tag_x_on(c):
    """``layer.OPT_TAG_X``, a plain call (see ``back.sent_on``)."""
    return c.get("tag_x", False)


def sgu_regs(c):
    """``layer.OPT_SGU_REGS``: the shared gate/up's x rows straight into its
    MFMA operands past a tile of 7168-wide rows (8), through an MFMA's 16."""
    return c.get("sgu_regs", False) and gemv.tile_rows(HIDDEN) < c["S"] <= gemv.TILE


def fin_two_shot(c):
    """The final all-reduce two-shot (``two_shot``) unless
    ``layer.OPT_FIN_ONE`` (one-shot through every served width)."""
    return two_shot(c["S"]) and not c.get("fin_one", False)


def lq_row(c):
    """LDS words of a token row of the quantized latent; ``pad_lq``
    (``layer.OPT_LDS_PAD``, few rows) 4 past a multiple of the 32 banks, so the
    token lanes of a ug operand read hit different banks."""
    return LAT // 8 + (4 if c.get("pad_lq", False) else 0)


def ls_row(c):
    """LDS words of a token row of the latent's scale codes at ``few_rows``."""
    return LAT // 32 + (1 if c.get("pad_lq", False) else 0)


def ip_row(c):
    """LDS words of a pick's INTER row (``load_inter``); ``pad_ip`` the bank
    rule of ``lq_row`` for down's operand reads."""
    return 48 + (4 if c.get("pad_ip", False) else 0)


def down_batch(c):
    """A wave's experts whose w2 is in flight together."""
    return c.get("down_batch", DOWN_BATCH)


def tl_stamp(c, k):
    """K2's timeline point ``k`` (``layer.TL_POINTS``), when the build stamps."""
    if c.get("tl_on", False):
        stamp(c["tl_on"], c["tls"], c["tid"], k)


def tanh_libm(x):
    """The ``tanhf`` of x to a few ulp: (1 - e) / (1 + e), e = exp(-2|x|), x's sign."""
    e = hw_exp2(abs(x) * fx.Float32(-2.0 * LOG2E))
    t = (fx.Float32(1.0) - e) / (fx.Float32(1.0) + e)
    return (x < fx.Float32(0.0)).select(-t, t)


def situ_vllm(g, u):
    """The ``situ_and_mul`` of vLLM on bf16 g, u:
    ((2 tanh(g/4)) (1 + tanh(g/2))) (25 tanh(u/25))."""
    a = fx.Float32(0.5 * BETA) * tanh_libm(g * fx.Float32(1.0 / BETA))
    a = a * (fx.Float32(1.0) + tanh_libm(g * fx.Float32(0.5)))
    return a * (fx.Float32(LBETA) * tanh_libm(u * fx.Float32(1.0 / LBETA)))


def tanh_aiter(x):
    """The ``act.tanh_f32`` of aiter: (1 - e) rcp(1 + e), e = exp2(|x| (-2 log2 e))."""
    e = hw_exp2(abs(x) * fx.Float32(-2.0 * LOG2E))
    t = (fx.Float32(1.0) - e) * hw_rcp(fx.Float32(1.0) + e)
    return (x > fx.Float32(0.0)).select(t, -t)


def situ_aiter(g, u):
    """The situv2 epilogue of aiter on fp32 accumulators."""
    sg = hw_rcp(fx.Float32(1.0) + hw_exp2(g * fx.Float32(-LOG2E)))
    a = (fx.Float32(BETA) * tanh_aiter(g * fx.Float32(1.0 / BETA))) * sg
    return (a * fx.Float32(LBETA)) * tanh_aiter(u * fx.Float32(1.0 / LBETA))


def e8m0_roundup(amax):
    """The ``_e8m0_roundup(amax, 6)`` of aiter: ceil code of amax * f32(1/6),
    at most 254."""
    wi = (amax * fx.Float32(1.0 / 6.0)).bitcast(fx.Int32)
    b = fx.Int32(fx.Uint32(wi + fx.Int32(0x7FFFFF)) >> fx.Uint32(23)) & 0xFF
    return fx.min(b, fx.Int32(254))


def pk_fp4_f32(old, a, b, scale, j):
    """Two f32 / scale -> E2M1 nibbles into byte j of ``old`` (RNE, saturating)."""
    return fx.Int32(
        rocdl.cvt_scalef32_pk_fp4_f32(
            T.i32,
            as_ir_value(fx.Int32(old)),
            as_ir_value(fx.Float32(a)),
            as_ir_value(fx.Float32(b)),
            as_ir_value(fx.Float32(scale)),
            j,
        )
    )


def pk_fp4_bf16(old, word, scale, j):
    """A packed bf16 pair word / scale -> E2M1 nibbles into byte j of ``old``."""
    v = fx.Vector.from_elements([fx.Int32(word)], fx.Int32).bitcast(fx.BFloat16)
    return fx.Int32(
        rocdl.cvt_scalef32_pk_fp4_bf16(
            T.i32,
            as_ir_value(fx.Int32(old)),
            as_ir_value(v),
            as_ir_value(fx.Float32(scale)),
            j,
        )
    )


# ---------------------------------------------------------------- early
@traced
def early_out(c, kind, i, q, red, t0, n):
    """Task (i, q) of ``kind`` (0 router, 1 latent, 2 sgu): its 16 rows for
    tokens t0 .. t0 + n. A K-split kind's parts q > 0 publish fp32 partials;
    part 0 adds them in part order and publishes the rows (router: fp32 to every
    rank's RLOG, latent: bf16 to every rank's LAT); sgu bf16 to SGU."""
    s, tid = c["S"], c["tid"]
    if const_expr((kind == 1) and few_rows(s)):
        latent_mx_out(c, i, q, red, t0, n)
    elif const_expr(kind == 2):
        if tid < (ROWS // 2) * n:
            rp = tid % (ROWS // 2)
            tl = tid // (ROWS // 2)
            v0 = bf16_round(row_sum(red, 2 * rp, tl))
            v1 = bf16_round(row_sum(red, 2 * rp + 1, tl))
            c["put_bf"](c["sgu"], (t0 + tl) * 2 * SI + i * ROWS + 2 * rp, [v0, v1])
    elif const_expr((kind == 0) and rlogp_on(c)):
        # (OPT_RLOG_PARTS) Every part's fp32 partial straight to
        # every rank's RLOGP (the route sums them), no part-0 hop
        if tid < ROWS * n:
            r = tid % ROWS
            t = t0 + tid // ROWS
            v = row_sum(red, r, tid // ROWS)
            for p in range_constexpr(TP):
                c["put"](c["rlogp"][p], rlogp_pair(c["rank"], q, s, t, i * ROWS + r), v)
    else:
        parts = R_PARTS if kind == 0 else L_PARTS
        region = c["rpart"] if kind == 0 else c["lpart"]
        if tid < ROWS * n:
            r = tid % ROWS
            tl = tid // ROWS
            t = t0 + tl
            v = row_sum(red, r, tl)
            at = lambda qq: ((i * parts + qq) * s + t) * ROWS + r  # noqa: E731
            if q > 0:
                c["put"](region, at(q), v)
            if q == 0:
                got = c["poll"]([(region, at(qq), 1) for qq in range(1, parts)])
                for qq in range_constexpr(parts - 1):
                    v = v + f32_of(got[qq][0])
                fx.ptr_store(v, c["av"] + tid)
        gpu.barrier()
        if const_expr(kind == 0):
            if (q == 0) & (tid < ROWS * n):
                r = tid % ROWS
                t = t0 + tid // ROWS
                v = fx.ptr_load(c["av"] + tid)
                for p in range_constexpr(TP):
                    c["put"](
                        c["peer"]["rlog"][p],
                        (c["rank"] * s + t) * (E // TP) + i * ROWS + r,
                        v,
                    )
        else:
            if (q == 0) & (tid < (ROWS // 2) * n):
                rp = tid % (ROWS // 2)
                tl = tid // (ROWS // 2)
                t = t0 + tl
                v0 = bf16_round(fx.ptr_load(c["av"] + (tl * ROWS + 2 * rp)))
                v1 = bf16_round(fx.ptr_load(c["av"] + (tl * ROWS + 2 * rp + 1)))
                col = c["rank"] * (LAT // TP) + i * ROWS + 2 * rp
                for p in range_constexpr(TP):
                    c["put_bf"](c["peer"]["lat"][p], t * LAT + col, [v0, v1])
    gpu.barrier()


@traced
def latent_mx_out(c, i, q, red, t0, n):
    """``early_out`` of the latent at ``few_rows``: an even group's part 0 ends
    the MXFP4 block of its rows and the odd group's (32 rows): the 4 partials in
    part order, bf16, then aiter's inline quant as ``load_latq`` -> every rank's
    LATQ4 (fp4 words, then a code a word). The other tasks publish partials."""
    s, tid = c["S"], c["tid"]
    region = c["lpart"]
    at = lambda ii, qq, t, r: ((ii * L_PARTS + qq) * s + t) * ROWS + r  # noqa: E731
    fin = (i % 2 == 0) & (q == 0)
    if (~fin) & (tid < ROWS * n):
        c["put"](
            region,
            at(i, q, t0 + tid // ROWS, tid % ROWS),
            row_sum(red, tid % ROWS, tid // ROWS),
        )
    if fin & (tid < 2 * ROWS * n):
        tl = tid // (2 * ROWS)
        r = tid % ROWS
        odd = tid % (2 * ROWS) >= ROWS
        t = t0 + tl
        a0 = odd.select(at(i + 1, 0, t, r), at(i, 1, t, r))
        a1 = odd.select(at(i + 1, 1, t, r), at(i, 1, t, r))
        got = c["poll"]([(region, a0, 1), (region, a1, 1)])
        p0, p1 = f32_of(got[0][0]), f32_of(got[1][0])
        v = odd.select(p0 + p1, row_sum(red, r, tl) + p0)
        fx.ptr_store(bf16_round(v), c["av"] + tid)
    gpu.barrier()
    if fin & (tid < 4 * n):
        tl = tid // 4
        qd = tid % 4
        t = t0 + tl
        vs = [fx.ptr_load(c["av"] + (tl * 2 * ROWS + k)) for k in range(2 * ROWS)]
        am = fx.Int32(0)
        for v in vs:
            am = fx.max(am, (v.bitcast(fx.Int32) >> 16) & 0x7FFF)
        code = e8m0_roundup((am << 16).bitcast(fx.Float32))
        scale = (code << 23).bitcast(fx.Float32)
        pk = fx.Int32(0)
        for j in range_constexpr(4):
            w = bf16_pair(
                fx.ptr_load(c["av"] + (tl * 2 * ROWS + 8 * qd + 2 * j)),
                fx.ptr_load(c["av"] + (tl * 2 * ROWS + 8 * qd + 2 * j + 1)),
            )
            pk = pk_fp4_bf16(pk, w.bitcast(fx.Int32), scale, j)
        kb = c["rank"] * (LAT // TP // 32) + i // 2
        for p in range_constexpr(TP):
            c["put_words"](c["peer"]["latq4"][p], t * (LAT // 8) + kb * 4 + qd, [pk])
            if qd == 0:
                c["put_words"](
                    c["peer"]["latq4"][p], s * LAT // 8 + t * (LAT // 32) + kb, [code]
                )
    gpu.barrier()


def early_shape(kind):
    """(K a part, parts) of an early kind: router a quarter, latent a half, sgu all."""
    return {
        0: (HIDDEN // R_PARTS, R_PARTS),
        1: (HIDDEN // L_PARTS, L_PARTS),
        2: (HIDDEN, 1),
    }[kind]


def early_loads(c, kind, i, q):
    """Early task (i, q) of ``kind``'s weights for this wave: issued as early as
    the CTA can, then ``early_compute`` takes them."""
    a = c["args"]
    klen, _ = early_shape(kind)
    if kind == 0:
        w, row0 = a["w_gate"], c["rank"] * (E // TP) + i * ROWS
    elif kind == 1:
        w, row0 = a["w_ld"], c["rank"] * (LAT // TP) + i * ROWS
    else:
        w, row0 = a["w_sgu"], i * ROWS
    return gemv.loads(c["lane"], c["wave"], w, row0, klen, ldk=HIDDEN, k0=q * klen)


@traced
def early_compute(c, kind, i, q, ops):
    """Early task (i, q): x's K slice (the input row, or -- ``xflags`` -- the
    row this launch's AttnRes stage publishes) against ``ops`` -> ``early_out``."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    klen, _ = early_shape(kind)
    xrow = klen + gemv.LDS_PAD
    xp = c.get("xpad", 1)  # pairs an XRDY slot (read here, not in a traced branch)
    # (OPT_TAG_X) The router's and the latent's x rows polled as
    # tagged pairs (the shared gate/up keeps XRDY and the plain rows)
    tagged = tag_x_on(c) and kind < 2
    if const_expr(tagged):
        src, cm = None, 0
    elif const_expr(c.get("xflags") is not None):
        if tid < c["xflags"]:
            c["poll"]([(c["xrdy"], tid * xp, 1)])
        gpu.barrier()
        src, cm = c["xbuf"], CM_DEV
    else:
        src, cm = c["args"]["x"], 0
    if const_expr(kind == 2 and sgu_regs(c) and not tagged):
        # (OPT_SGU_REGS) Every row in one pass, x straight into the MFMA
        # operands: no LDS tile, no 8-row tiles of the 7168-wide rows
        acc = gemv.mfmas_regs(lane, wave, src, klen, s, ops, cm, ldk=HIDDEN)
        fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
        gpu.barrier()
        early_out(c, kind, i, q, red, 0, s)
        return
    # a tile of x rows at a time, the weights held over them
    for t0, n in gemv.token_tiles(s, gemv.tile_rows(klen)):
        if const_expr(tagged):
            poll_rows_to_lds(c, c["xt"], klen, n, c["xl"], xrow, HIDDEN, q * klen, t0)
        else:
            # (``loads_first``: the KDA run kernel's contexts)
            copy = gemv.rows_to_lds_first if c.get("loads_first") else gemv.rows_to_lds
            copy(tid, src, klen, n, c["xl"], xrow, cm, ldk=HIDDEN, k0=q * klen, t0=t0)
        acc = gemv.mfmas(lane, wave, c["xl"], xrow, klen, n, ops)
        fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
        gpu.barrier()
        early_out(c, kind, i, q, red, t0, n)


@traced
def stage_early(c, bid):
    """K2b alone: CTA bid's early task (router parts, latent parts, sgu)."""
    lb = bid - R_TASKS
    gb = bid - R_TASKS - L_TASKS
    if bid < R_TASKS:
        early_compute(
            c,
            0,
            bid // R_PARTS,
            bid % R_PARTS,
            early_loads(c, 0, bid // R_PARTS, bid % R_PARTS),
        )
    if (bid >= R_TASKS) & (bid < R_TASKS + L_TASKS):
        early_compute(
            c,
            1,
            lb // L_PARTS,
            lb % L_PARTS,
            early_loads(c, 1, lb // L_PARTS, lb % L_PARTS),
        )
    if bid >= R_TASKS + L_TASKS:
        early_compute(c, 2, gb, 0, early_loads(c, 2, gb, 0))


# ---------------------------------------------------------------- route
def _okey(v):
    """An order-preserving uint32 key of an f32 (larger float, larger key)."""
    b = v.bitcast(fx.Int32)
    neg = b < fx.Int32(0)
    return fx.Uint32(neg.select(~b, b ^ fx.Int32(-2147483648)))


@traced
def _route_out(c, t, red, sel, rank, me, ms):
    """The picks' sigmoids in rank order (red[192 ..]), summed serially (aiter's
    renorm, IEEE 1 / sum) -> ROUTE (expert, weight) at the pick's rank."""
    if sel:
        fx.ptr_store(ms, red + (192 + rank))
    total = fx.Float32(0.0)
    for j in range_constexpr(TOPK):
        total = total + fx.ptr_load(red + (192 + j))
    inv = fx.Float32(1.0) / total
    if sel:
        c["put"](
            c["route"], t * 2 * TOPK + rank, fx.min(fx.max(me, 0), fx.Int32(E - 1))
        )
        c["put"](c["route"], t * 2 * TOPK + TOPK + rank, ms * inv)


@traced
def route_parts(c, t):
    """(OPT_RLOG_PARTS) Token t's router partials (every rank's 4 K
    parts, RLOGP) -> LDS `vals[part][expert]`, wave q < R_PARTS polling part
    q (one batch: the 14 experts of its lane); ``stage_route`` sums each
    expert's parts in part order, as the router's part 0 did."""
    s, lane, wave = c["S"], c["lane"], c["wave"]
    if wave < R_PARTS:
        per = E // 64
        specs = []
        for i in range_constexpr(per):
            e = lane + 64 * i
            src = e // (E // TP)
            specs.append(
                (c["rlogp_own"], rlogp_pair(src, wave, s, t, e % (E // TP)), 1)
            )
        got = c["poll"](specs, batch=per)
        for i in range_constexpr(per):
            fx.ptr_store(f32_of(got[i][0]), c["vals"] + (wave * E + lane + 64 * i))
        tl_stamp(c, 26)
    gpu.barrier()


def rlogp_pair(src, q, s, t, r):
    """(OPT_RLOG_PARTS) RLOGP's pair of (source rank, K part q,
    token t, the rank's router row r)."""
    return ((src * R_PARTS + q) * s + t) * (E // TP) + r


def rlogp_on(c):
    return c.get("rlog_parts", False)


def batch_on(c):
    return c.get("batch", False)


RANK_UNROLL = 8  # (``plan.k2sync``) candidates compared a round


@traced
def _rank_bounded(mki, mk, me, n_c):
    """(``plan.k2sync``) ``stage_route``'s candidate rank, the candidates read
    lane by lane RANK_UNROLL a round only as far as there are candidates (n_c,
    wave-uniform, <= 64): the same count as the 64 unrolled readlanes, whose
    lanes past n_c add nothing."""
    nc = uniform(n_c)
    rank = fx.Int32(0)
    j0 = fx.Int32(0)
    while j0 < nc:
        for u in range_constexpr(RANK_UNROLL):
            j = j0 + u
            ok = fx.Uint32(readlane(mki, j))
            oe = readlane(me, j)
            before = ((ok > mk) | ((ok == mk) & (oe < me))) & (j < nc)
            rank = rank + before.select(fx.Int32(1), fx.Int32(0))
        j0 = uniform(j0 + RANK_UNROLL)
    return rank


@traced
def route_bias(c):
    """(layer.OPT_WAITS, with OPT_RLOG_PARTS) ``stage_route``'s bias loads
    (wave 0, 14 a lane), issued before ``route_parts`` polls: in flight across
    that poll, as they were across ``stage_route``'s own before the parts."""
    per = E // 64
    lane, wave, bias = c["lane"], c["wave"], c["args"]["bias"]
    bv = fx.Vector.filled(per, 0.0, fx.Float32)
    if wave == 0:
        bv = fx.Vector.from_elements(
            [bo_ld_f32(bias, lane + 64 * i) for i in range(per)], fx.Float32
        )
    return bv


@traced
def stage_route(c, t, bias_v=None):
    """Token t (wave 0): 896 logits, 14 a lane (expert lane + 64 i) -> sigmoid
    (v_rcp) + bias -> the top-16 by (key desc, lower expert first) -> the
    pre-bias sigmoids renormalized in that order (IEEE 1 / sum). The top-16 is
    found from a lower bound, the 16th largest lane max (16 lanes hold a key >=
    it: so does the 16th largest key), by one ballot a bit; the keys >= it (the
    candidates, ~20-30) are compacted in expert order and each ranked against
    the others (readlane), its rank the pick's slot. More than 64 candidates
    (a warmup's NaN row): the full radix select over all 14 keys a lane."""
    lane, wave, red = c["lane"], c["wave"], c["red"]
    a = c["args"]
    coarse = 16 if c.get("route_bound", False) else 0
    if wave == 0:
        s = c["S"]
        per = E // 64
        # the bias loads in flight across the poll
        if const_expr(bias_v is None):
            bias = [bo_ld_f32(a["bias"], lane + 64 * i) for i in range(per)]
        else:
            bias = [fx.Float32(bias_v[i]) for i in range(per)]
        if const_expr(rlogp_on(c)):
            # (OPT_RLOG_PARTS) The parts' sums from LDS (``route_parts``)
            lgs = []
            for i in range_constexpr(per):
                e = lane + 64 * i
                v = fx.ptr_load(c["vals"] + e)
                for q in range_constexpr(1, R_PARTS):
                    v = v + fx.ptr_load(c["vals"] + (q * E + e))
                lgs.append(v)
        else:
            specs = []
            for i in range_constexpr(per):
                e = lane + 64 * i
                src = e // (E // TP)
                specs.append(
                    (
                        c["peer"]["rlog_own"],
                        (src * s + t) * (E // TP) + e % (E // TP),
                        1,
                    )
                )
            # (OPT_BATCH) One batch (POLL_MAX would split the 14)
            got = c["poll"](specs, batch=per) if batch_on(c) else c["poll"](specs)
            lgs = [f32_of(got[i][0]) for i in range(per)]
        keys, sigs = [], []
        for i in range_constexpr(per):
            lg = lgs[i]
            sg = hw_rcp(fx.Float32(1.0) + hw_exp2(lg * fx.Float32(-LOG2E)))
            sc = sg + bias[i]
            # a NaN logit (a warmup's garbage row) ranks last
            keys.append(_okey((sc == sc).select(sc, fx.Float32(-3.0e38))))
            sigs.append((sg == sg).select(sg, fx.Float32(0.0)))

        def count_ge(th):
            n = fx.Int32(0)
            for i in range_constexpr(per):
                n = n + popcount(ballot(keys[i] >= th))
            return n

        lm = keys[0]
        for i in range_constexpr(1, per):
            lm = (keys[i] > lm).select(keys[i], lm)
        # A prefix of the lane-max threshold is a valid lower bound.
        # If more than a wave survives, refine the remaining bits before
        # resorting to full radix selection. Rank always uses all bits.
        t0 = fx.Uint32(0)
        for bit in range_constexpr(31, coarse - 1, -1):
            cand = t0 | fx.Uint32(1 << bit)
            t0 = (popcount(ballot(lm >= cand)) >= TOPK).select(cand, t0)
        n_c = count_ge(t0)
        # Separate compile-time specialization from the wave-uniform branch.
        if const_expr(coarse):  # noqa: SIM102
            if unlikely(n_c > 64):
                for bit in range_constexpr(coarse - 1, -1, -1):
                    cand = t0 | fx.Uint32(1 << bit)
                    t0 = (popcount(ballot(lm >= cand)) >= TOPK).select(cand, t0)
                n_c = count_ge(t0)
        tl_stamp(c, 27)
        if unlikely(n_c > 64):
            # the 16th largest key by a 32-step bit search; selected: key > th,
            # then the lowest experts with key == th
            th = fx.Uint32(0)
            for bit in range_constexpr(31, -1, -1):
                cand = th | fx.Uint32(1 << bit)
                th = (count_ge(cand) >= TOPK).select(cand, th)
            n_gt = fx.Int32(0)
            for i in range_constexpr(per):
                n_gt = n_gt + popcount(ballot(keys[i] > th))
            need = fx.Int32(TOPK) - n_gt
            eq_before = fx.Int32(0)
            sel_before = fx.Int32(0)
            for i in range_constexpr(per):
                eqb = ballot(keys[i] == th)
                eq_rank = eq_before + lanes_below(eqb, lane)
                sel = (keys[i] > th) | ((keys[i] == th) & (eq_rank < need))
                selb = ballot(sel)
                pos = sel_before + lanes_below(selb, lane)
                if sel:
                    fx.ptr_store(keys[i].bitcast(fx.Float32), red + pos * 3)
                    fx.ptr_store(
                        fx.Int32(lane + 64 * i).bitcast(fx.Float32),
                        red + (pos * 3 + 1),
                    )
                    fx.ptr_store(sigs[i], red + (pos * 3 + 2))
                eq_before = eq_before + popcount(eqb)
                sel_before = sel_before + popcount(selb)
            # rank the 16 by key descending, the lower expert first on a tie
            q = fx.min(lane, TOPK - 1)
            mk = fx.Uint32(fx.ptr_load(red + q * 3).bitcast(fx.Int32))
            me = fx.ptr_load(red + (q * 3 + 1)).bitcast(fx.Int32)
            ms = fx.ptr_load(red + (q * 3 + 2))
            rank = fx.Int32(0)
            for j in range_constexpr(TOPK):
                ok = fx.Uint32(fx.ptr_load(red + j * 3).bitcast(fx.Int32))
                oe = fx.ptr_load(red + (j * 3 + 1)).bitcast(fx.Int32)
                before = (ok > mk) | ((ok == mk) & (oe < me))
                rank = rank + before.select(fx.Int32(1), fx.Int32(0))
            _route_out(c, t, red, lane < TOPK, rank, me, ms)
        else:
            # the candidates -> red (keys, experts, sigmoids), in expert order
            cbefore = fx.Int32(0)
            for i in range_constexpr(per):
                cb = ballot(keys[i] >= t0)
                pos = cbefore + lanes_below(cb, lane)
                if keys[i] >= t0:
                    fx.ptr_store(keys[i].bitcast(fx.Float32), red + pos)
                    fx.ptr_store(
                        fx.Int32(lane + 64 * i).bitcast(fx.Float32), red + (64 + pos)
                    )
                    fx.ptr_store(sigs[i], red + (128 + pos))
                cbefore = cbefore + popcount(cb)
            # lane j: candidate j, its rank = the candidates before it
            q = fx.min(lane, n_c - 1)
            mki = fx.ptr_load(red + q).bitcast(fx.Int32)
            mk = fx.Uint32(mki)
            me = fx.ptr_load(red + (64 + q)).bitcast(fx.Int32)
            ms = fx.ptr_load(red + (128 + q))
            if const_expr(k2sync()):
                rank = _rank_bounded(mki, mk, me, n_c)
            else:
                rank = fx.Int32(0)
                for j in range_constexpr(64):
                    ok = fx.Uint32(readlane(mki, j))
                    oe = readlane(me, j)
                    before = ((ok > mk) | ((ok == mk) & (oe < me))) & (j < n_c)
                    rank = rank + before.select(fx.Int32(1), fx.Int32(0))
            tl_stamp(c, 28)
            _route_out(c, t, red, (lane < n_c) & (rank < TOPK), rank, me, ms)
        tl_stamp(c, 29)
    gpu.barrier()


def bo_ld_f32(ptr, i):
    return fx.Float32(bo.buffer_load(rsrc(ptr), i, vec_width=1, dtype=T.f32))


def route_id(rt, j):
    """Pick j's (t TOPK + k) expert, clamped to [0, E)."""
    return fx.max(
        fx.min(fx.ptr_load(rt["route"] + (j // TOPK * 2 * TOPK + j % TOPK)), E - 1), 0
    )


@traced
def poll_route(c):
    """ROUTE -> LDS (ids, weights)."""
    s, tid, rt = c["S"], c["tid"], c["rt"]
    n = s * 2 * TOPK
    per = (n + THREADS - 1) // THREADS
    got = c["poll"](
        [(c["route"], fx.min(tid + THREADS * i, n - 1), 1) for i in range(per)]
    )
    for i in range_constexpr(per):
        if tid + THREADS * i < n:
            fx.ptr_store(got[i][0], rt["route"] + (tid + THREADS * i))


@traced
def load_route_few(c):
    """``few_rows``: ROUTE -> LDS, then U, the experts with picks (ascending):
    each expert's slot (``eslot``, a flag first), each slot's expert, and
    ``kof[slot][t]``, token t's top-k index of the slot's expert (-1: not
    picked). Returns |U|, the pick tiles' count."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    rt = c["rt"]
    npk = s * TOPK
    assert npk <= THREADS and 2 * THREADS >= E
    poll_route(c)
    tl_stamp(c, 24)
    for i in range_constexpr((E + THREADS - 1) // THREADS):
        e = tid + THREADS * i
        if e < E:
            fx.ptr_store(fx.Int32(0), rt["eslot"] + e)
    nk = max_u(s) * s
    for i in range_constexpr((nk + THREADS - 1) // THREADS):
        j = tid + THREADS * i
        if j < nk:
            fx.ptr_store(fx.Int32(-1), rt["kof"] + j)
    gpu.barrier()
    if tid < npk:
        fx.ptr_store(fx.Int32(1), rt["eslot"] + route_id(rt, tid))
    gpu.barrier()
    e0 = fx.min(2 * tid, E - 1)
    f0 = (2 * tid < E).select(fx.ptr_load(rt["eslot"] + e0), fx.Int32(0))
    f1 = (2 * tid + 1 < E).select(
        fx.ptr_load(rt["eslot"] + fx.min(2 * tid + 1, E - 1)), fx.Int32(0)
    )
    off, tot = block_excl_scan(f0 + f1, lane, wave, c["scan"])
    gpu.barrier()
    if f0 == 1:
        fx.ptr_store(off, rt["eslot"] + 2 * tid)
        fx.ptr_store(fx.Int32(2 * tid), rt["expert"] + off)
    if f1 == 1:
        fx.ptr_store(off + f0, rt["eslot"] + 2 * tid + 1)
        fx.ptr_store(fx.Int32(2 * tid + 1), rt["expert"] + off + f0)
    gpu.barrier()
    if tid < npk:
        slot = fx.ptr_load(rt["eslot"] + route_id(rt, tid))
        fx.ptr_store(tid % TOPK, rt["kof"] + (slot * s + tid // TOPK))
    gpu.barrier()
    return uniform(tot)


@traced
def load_route(c):
    """ROUTE -> LDS (ids, weights), then U, the experts with picks (ascending),
    and their pick tiles: each expert's slot, each slot's expert, first pick
    and first tile, the picks (t TOPK + k) in slot order (a slot's tokens
    ascending) and each tile's slot. A pick ORs its token's bit into its
    expert's bitmap (``redi``): a slot's picks are the bitmap's popcount, a
    pick's rank in its slot the bits below its token. The bitmaps are the same
    whatever order the ORs land in, so every CTA lays out the same table.
    Returns the pick tiles' count. At ``few_rows``, ``load_route_few``."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    if const_expr(few_rows(s)):
        return load_route_few(c)
    rt, mask = c["rt"], c["redi"]
    assert s <= MAX_S and 2 * THREADS >= E and MASK_WORDS * E <= WAVES * 256
    poll_route(c)
    for i in range_constexpr((MASK_WORDS * E + THREADS - 1) // THREADS):
        j = tid + THREADS * i
        if j < MASK_WORDS * E:
            fx.ptr_store(fx.Int32(0), mask + j)
    gpu.barrier()
    npk = s * TOPK
    for i in range_constexpr((npk + THREADS - 1) // THREADS):
        j = tid + THREADS * i
        if j < npk:
            t = j // TOPK
            fx.llvm.atomic_or(
                mask + (route_id(rt, j) * MASK_WORDS + t // 32),
                fx.Int32(1) << (t % 32),
                syncscope="workgroup",
            )
    gpu.barrier()
    # experts 2 tid, 2 tid + 1: one scan of (slots, picks, tiles) packed in
    # 10, 11 and 10 bits (totals <= 896, 1024, 960)
    assert E < 1 << 10 and npk < 1 << 11 and max_tiles(s) < 1 << 10
    cnt = []
    for j in range_constexpr(2):
        e = fx.min(2 * tid + j, E - 1)
        n_e = fx.Int32(0)
        for w in range_constexpr(MASK_WORDS):
            n_e = n_e + popcount(fx.ptr_load(mask + (e * MASK_WORDS + w)))
        cnt.append((2 * tid + j < E).select(n_e, fx.Int32(0)))
    packed = [
        (n_e > 0).select(fx.Int32(1), fx.Int32(0))
        + (n_e << 10)
        + (((n_e + PTILE - 1) // PTILE) << 21)
        for n_e in cnt
    ]
    off, tot = block_excl_scan(packed[0] + packed[1], lane, wave, c["scan"])
    for j in range_constexpr(2):
        e = 2 * tid + j
        at = off if j == 0 else off + packed[0]
        slot = at & 1023
        tile0 = (at >> 21) & 1023
        if cnt[j] > 0:
            fx.ptr_store(slot, rt["eslot"] + e)
            fx.ptr_store(fx.Int32(e), rt["expert"] + slot)
            fx.ptr_store((at >> 10) & 2047, rt["first"] + slot)
            fx.ptr_store(tile0, rt["tfirst"] + slot)
            for q in range_constexpr((s + PTILE - 1) // PTILE):
                if q * PTILE < cnt[j]:
                    fx.ptr_store(slot, rt["tslot"] + (tile0 + q))
    if tid == 0:
        fx.ptr_store(fx.Int32(npk), rt["first"] + (tot & 1023))
        fx.ptr_store((tot >> 21) & 1023, rt["tfirst"] + (tot & 1023))
    gpu.barrier()
    for i in range_constexpr((npk + THREADS - 1) // THREADS):
        j = tid + THREADS * i
        if j < npk:
            t = j // TOPK
            e = route_id(rt, j)
            slot = fx.ptr_load(rt["eslot"] + e)
            # the tokens below t that picked e: the picks before j in its slot
            rank = fx.Int32(0)
            for w in range_constexpr(MASK_WORDS):
                word = fx.ptr_load(mask + (e * MASK_WORDS + w))
                lo = t - 32 * w
                keep = (lo >= 32).select(
                    fx.Int32(-1),
                    (lo > 0).select((fx.Int32(1) << fx.max(lo, 0)) - 1, fx.Int32(0)),
                )
                rank = rank + popcount(word & keep)
            fx.ptr_store(j, rt["order"] + (fx.ptr_load(rt["first"] + slot) + rank))
    gpu.barrier()
    return uniform((tot >> 21) & 1023)


def pick_tile(c, tile):
    """Pick tile ``tile``: (its slot, its first pick's position in the pick
    order, its picks)."""
    rt = c["rt"]
    slot = uniform(fx.ptr_load(rt["tslot"] + tile))
    first = fx.ptr_load(rt["first"] + slot)
    p0 = first + (tile - fx.ptr_load(rt["tfirst"] + slot)) * PTILE
    n = fx.min(fx.ptr_load(rt["first"] + (slot + 1)) - p0, PTILE)
    return slot, uniform(p0), uniform(n)


@traced
def load_latq4(c):
    """``load_latq`` at ``few_rows``: the producer quantized
    (``latent_mx_out``); a thread a block's 4 words and its code, one poll batch."""
    s, tid = c["S"], c["tid"]
    nblk = s * (LAT // 32)
    its = (nblk + THREADS - 1) // THREADS
    bs = [fx.min(tid + THREADS * i, nblk - 1) for i in range(its)]
    lq = c["peer"]["latq4_own"]
    ws = [b // (LAT // 32) * (LAT // 8) + b % (LAT // 32) * 4 for b in bs]
    specs = [
        sp
        for b, w0 in zip(bs, ws)
        for sp in ((lq, w0, 2), (lq, w0 + 2, 2), (lq, s * LAT // 8 + b, 1))
    ]
    got = c["poll"](specs, batch=3 * its)
    for i in range_constexpr(its):
        if tid + THREADS * i < nblk:
            v = fx.Vector.from_elements(got[3 * i] + got[3 * i + 1], fx.Int32)
            tq, bq = bs[i] // (LAT // 32), bs[i] % (LAT // 32)
            fx.ptr_store(v, c["latq"] + (tq * lq_row(c) + bq * 4))
            fx.ptr_store(got[3 * i + 2][0], c["latsc"] + (tq * ls_row(c) + bq))
    gpu.barrier()


@traced
def load_latq(c):
    """LAT (every rank's 448 columns) -> MXFP4 as aiter's inline quant: a
    thread a (token, 32-block): amax of |bf16| bits, the ceil code of amax / 6,
    v_cvt_scalef32_pk_fp4_bf16 -> latq words, latsc codes (a word each at
    ``few_rows``, else 4 a word)."""
    s, tid = c["S"], c["tid"]
    nblk = s * (LAT // 32)
    if const_expr(not few_rows(s)):
        # latsc: a word 4 codes (K blocks 4 st ..), ORed in
        for i in range_constexpr((nblk // 4 + THREADS - 1) // THREADS):
            j = tid + THREADS * i
            if j < nblk // 4:
                fx.ptr_store(fx.Int32(0), c["latsc"] + j)
        gpu.barrier()
    for i in range_constexpr((nblk + THREADS - 1) // THREADS):
        b = fx.min(tid + THREADS * i, nblk - 1)
        t = b // (LAT // 32)
        kb = b % (LAT // 32)
        base = (t * LAT + kb * 32) // 2
        # the block's 16 pairs as 8 x 16 B loads: one poll batch
        got = c["poll"]([(c["peer"]["lat_own"], base + 2 * j, 2) for j in range(8)])
        ws = [got[j // 2][j % 2] for j in range(16)]
        am = fx.Int32(0)
        for w in ws:
            am = fx.max(am, w & 0x7FFF)
            am = fx.max(am, (w >> 16) & 0x7FFF)
        amax = (am << 16).bitcast(fx.Float32)
        code = e8m0_roundup(amax)
        scale = (code << 23).bitcast(fx.Float32)
        if tid + THREADS * i < nblk:
            for q in range_constexpr(4):
                pk = fx.Int32(0)
                for j in range_constexpr(4):
                    pk = pk_fp4_bf16(pk, ws[4 * q + j], scale, j)
                fx.ptr_store(pk, c["latq"] + (t * (LAT // 8) + kb * 4 + q))
            if const_expr(few_rows(s)):
                fx.ptr_store(code, c["latsc"] + (t * (LAT // 32) + kb))
            else:
                fx.llvm.atomic_or(
                    c["latsc"] + (t * (LAT // 128) + kb // 4),
                    code << ((kb % 4) * 8),
                    syncscope="workgroup",
                )
    gpu.barrier()


# ---------------------------------------------------------------- ug
def w13_scale_word(e, rg, st, lane):
    """The dword of aiter's gate_up=False ``shuffle_scale`` holding (row rg 16 +
    lane % 16, K block 4 st + lane / 16) for st's pair and rg's pair: byte
    (st % 2) 2 + rg % 2."""
    n1 = rg // 2
    k1 = st // 2
    return (
        e * (2 * RI * (W13_K // 32) // 4)
        + ((n1 * (W13_STEPS // 2) + k1) * 4 + lane // 16) * 16
        + lane % 16
    )


def ug_loads(c, task):
    """Task ``task``'s w13 operands for this wave (its row group, its K half)
    and their scale words: issued a task ahead (``stage_ug`` takes them)."""
    lane, wave = c["lane"], c["wave"]
    a, rt = c["args"], c["rt"]
    if const_expr(few_rows(c["S"])):
        slot = task // UG_GROUPS
    else:
        slot = uniform(fx.ptr_load(rt["tslot"] + task // UG_GROUPS))
    g = task % UG_GROUPS
    e = uniform(fx.ptr_load(rt["expert"] + slot))
    rgl = wave % 4  # 0, 1 gate; 2, 3 up
    half = wave // 4
    rg = (rgl // 2) * (RI // ROWS) + 2 * g + rgl % 2
    r_w = rsrc(a["w13"])
    base = e * (2 * RI * W13_K // 8)
    steps = [half * (W13_STEPS // 2) + i for i in range(W13_STEPS // 2)]
    av = [fp4_tile_load(r_w, base, rg, W13_K, st, lane * 4) for st in steps]
    r_s = rsrc(a["w13s"])
    sw = [
        fx.Int32(
            bo.buffer_load(
                r_s, w13_scale_word(e, rg, st, lane), vec_width=1, dtype=T.i32
            )
        )
        for st in steps[::2]
    ]
    return av + sw


def ug_latent(c, ugp):
    """Load the first ugp-2 fixed (token, K) operands for reuse by this lane."""
    if ugp <= 2 or c["S"] > 8:
        return ()
    lane, wave = c["lane"], c["wave"]
    t = fx.min(lane % 16, c["S"] - 1)
    h0 = (wave // 4) * (W13_STEPS // 2)
    kb = lane // 16
    qa = c["latq"] + (t * lq_row(c) + h0 * 16 + kb * 4)
    sq = c["latsc"] + (t * ls_row(c) + h0 * 4 + kb)
    return tuple(
        (
            fx.Vector(
                fx.ptr_load(qa + 16 * i, result_type=fx.Vector.make_type(4, fx.Int32))
            ),
            fx.ptr_load(sq + 4 * i),
        )
        for i in range(min(ugp - 2, W13_STEPS // 2))
    )


@traced
def stage_ug(c, task, ops, latent=()):
    """Pick tile task / 12, 32-column group task % 12: gate rows 32 g .. and up
    rows 384 + 32 g .. of the tile's expert (``ops``: ``ug_loads``) against its
    picks' MXFP4 latent rows (a lane's column a pick); SiTUv2; MXFP4 a 32-column
    group -> INTER / ISC of each pick. At ``few_rows`` the slot's tile is
    every token (a lane's column a token), its picks those with a ``kof``."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    rt = c["rt"]
    few = few_rows(s)
    if const_expr(few):
        slot = task // UG_GROUPS
    else:
        _, p0, n = pick_tile(c, task // UG_GROUPS)
    g = task % UG_GROUPS
    rgl = wave % 4
    half = wave // 4
    rg = (rgl // 2) * (RI // ROWS) + 2 * g + rgl % 2
    steps = [half * (W13_STEPS // 2) + i for i in range(W13_STEPS // 2)]
    av = ops[: len(steps)]
    sw = ops[len(steps) :]
    if const_expr(few):
        t = fx.min(lane % 16, s - 1)
    else:
        t = fx.ptr_load(rt["order"] + (p0 + fx.min(lane % 16, n - 1))) // TOPK
    kb = lane // 16
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    ugp = c.get("ug_ptr", 0)
    if const_expr(ugp):
        # (the run kernel) the operands' LDS addresses as one base a region +
        # a constant a step, the base made in the task (``ugp`` 2: behind a
        # zero the compiler cannot fold, so no address is held across the
        # tasks): a register a step (28) starves the MFMA chain of registers
        # and its reads then go read / wait / MFMA, not a step ahead
        h0 = half * (W13_STEPS // 2)
        if const_expr(ugp >= 2):
            h0 = h0 + (task >> 30)
        qa = c["latq"] + (t * lq_row(c) + h0 * 16 + kb * 4)
        if const_expr(few):
            sq = c["latsc"] + (t * ls_row(c) + h0 * 4 + kb)
        else:
            sq = c["latsc"] + (t * (LAT // 128) + h0)
    for i in range_constexpr(len(steps)):
        st = steps[i]
        if const_expr(i < len(latent)):
            bw, sb = latent[i]
            sa = (sw[i // 2] >> ((st % 2) * 16 + (rg % 2) * 8)) & 0xFF
            acc = mfma_scaled(av[i], bw, acc, sa, sb, FP4, FP4, 0, 0)
            continue
        if const_expr(ugp):
            bw = fx.Vector(
                fx.ptr_load(qa + 16 * i, result_type=fx.Vector.make_type(4, fx.Int32))
            )
            if const_expr(few):
                sb = fx.ptr_load(sq + 4 * i)
            else:
                sb = (fx.ptr_load(sq + i) >> (kb * 8)) & 0xFF
            sa = (sw[i // 2] >> ((st % 2) * 16 + (rg % 2) * 8)) & 0xFF
            acc = mfma_scaled(av[i], bw, acc, sa, sb, FP4, FP4, 0, 0)
            continue
        bw = fx.Vector(
            fx.ptr_load(
                c["latq"] + (t * lq_row(c) + st * 16 + kb * 4),
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
        )
        if const_expr(few):
            sb = fx.ptr_load(c["latsc"] + (t * ls_row(c) + st * 4 + kb))
        else:
            sb = (fx.ptr_load(c["latsc"] + (t * (LAT // 128) + st)) >> (kb * 8)) & 0xFF
        # the code's byte (st % 2) 2 + rg % 2 of the word; rg % 2 is the wave's
        sa = (sw[i // 2] >> ((st % 2) * 16 + (rg % 2) * 8)) & 0xFF
        acc = mfma_scaled(av[i], bw, acc, sa, sb, FP4, FP4, 0, 0)
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    # thread (pick, column): g / u summed over the K halves, SiTUv2
    tt = tid // 32
    col = tid % 32
    if const_expr(few):
        live = tt < s
        tt = fx.min(tt, s - 1)
        k = fx.ptr_load(rt["kof"] + (slot * s + tt))
        live = live & (k >= 0)
    else:
        live = tt < n
        tt = fx.min(tt, n - 1)
    first = col < 16  # gate / up row group 0 (waves 0, 2) or 1 (1, 3); +4: K's 2nd half
    r = col % 16
    gv = first.select(
        row_sum(red, r, tt, waves=(0, 4)), row_sum(red, r, tt, waves=(1, 5))
    )
    uv = first.select(
        row_sum(red, r, tt, waves=(2, 6)), row_sum(red, r, tt, waves=(3, 7))
    )
    v = situ_aiter(gv, uv)
    amax = butterfly(abs(v), (16, 8, 4, 2, 1), fx.max)
    code = e8m0_roundup(amax)
    if const_expr(c.get("ug_wave", False)):
        # Eight adjacent columns supply a packed word. One lane per pair
        # converts to FP4, then the first lane in each group collects the
        # bytes with DPP. All lanes participate until the final store.
        wave_scale = (code << 23).bitcast(fx.Float32)
        wave_pk = pk_fp4_f32(fx.Int32(0), v, xshfl(v, 1), wave_scale, 0)
        wave_pk = wave_pk | (xshfl(wave_pk, 2) << 8)
        wave_pk = wave_pk | (xshfl(wave_pk, 4) << 16)
        if live & (col % 8 == 0):
            wave_pick = tt * TOPK + k
            c["put_words"](c["inter"], wave_pick * 48 + g * 4 + col // 8, [wave_pk])
            if col == 0:
                c["put"](c["isc"], wave_pick * UG_GROUPS + g, code)
        gpu.barrier()
        return
    # the values through red, its MFMA sums read
    gpu.barrier()
    fx.ptr_store(v, red + tid)
    gpu.barrier()
    if live & (col < 4):
        scale = (code << 23).bitcast(fx.Float32)
        pk = fx.Int32(0)
        for j in range_constexpr(4):
            x0 = fx.ptr_load(red + (tt * 32 + col * 8 + 2 * j))
            x1 = fx.ptr_load(red + (tt * 32 + col * 8 + 2 * j + 1))
            pk = pk_fp4_f32(pk, x0, x1, scale, j)
        if const_expr(few):
            pick = tt * TOPK + k
        else:
            pick = fx.ptr_load(rt["order"] + (p0 + tt))
        c["put_words"](c["inter"], pick * 48 + g * 4 + col, [pk])
        if col == 0:
            c["put"](c["isc"], pick * UG_GROUPS + g, code)
    gpu.barrier()


# ---------------------------------------------------------------- queues
@traced
def load_inter(c):
    """Every pick's INTER words and ISC codes -> LDS."""
    s, tid = c["S"], c["tid"]
    nw = s * TOPK * 48
    per = (nw + THREADS - 1) // THREADS
    nc = s * TOPK * UG_GROUPS
    perc = (nc + THREADS - 1) // THREADS
    light = c.get("inter_light", 0)  # (not inside the traced `if`)
    if const_expr(light > 0):
        # (layer.OPT_LEAN) the long wait for the last ug task spins
        # on one pair a thread of ``light`` waves, spread over the picks and
        # their ug groups, not on every pair of INTER; the full poll below
        # checks every tag as before
        nth = 64 * light
        if tid < nth:
            c["poll"](
                [(c["inter"], (tid * (nw // nth) + (tid % UG_GROUPS) * 4) % nw, 1)]
            )
        gpu.barrier()
    if const_expr(bool(c.get("lean", 0) & 2)):
        # (layer.OPT_LEAN) two pairs (16 B) a load, not one: half the load
        # steps a poll round for the same words in the same LDS words
        assert nw % 2 == 0 and nc % 2 == 0
        hw, hc = nw // 2, nc // 2
        per2 = (hw + THREADS - 1) // THREADS
        perc2 = (hc + THREADS - 1) // THREADS
        qi = [fx.min(tid + THREADS * i, hw - 1) for i in range(per2)]
        qc = [fx.min(tid + THREADS * i, hc - 1) for i in range(perc2)]
        both = c["poll"](
            [(c["inter"], 2 * q, 2) for q in qi] + [(c["isc"], 2 * q, 2) for q in qc],
            batch=per2 + perc2,
        )
        for i in range_constexpr(per2):
            if tid + THREADS * i < hw:
                for h in range_constexpr(2):
                    ix = 2 * (tid + THREADS * i) + h
                    fx.ptr_store(
                        both[i][h], c["interq"] + ((ix // 48) * ip_row(c) + ix % 48)
                    )
        for i in range_constexpr(perc2):
            if tid + THREADS * i < hc:
                for h in range_constexpr(2):
                    fx.ptr_store(
                        both[per2 + i][h], c["intsc"] + (2 * (tid + THREADS * i) + h)
                    )
        gpu.barrier()
    else:
        ispecs = [
            (c["inter"], fx.min(tid + THREADS * i, nw - 1), 1) for i in range(per)
        ]
        cspecs = [(c["isc"], fx.min(tid + THREADS * i, nc - 1), 1) for i in range(perc)]
        if const_expr(batch_on(c) and per + perc <= 16):
            # (OPT_BATCH) INTER and ISC in one poll batch (one round
            # trip once the last ug task landed, not two)
            both = c["poll"](ispecs + cspecs, batch=per + perc)
            got, gc = both[:per], both[per:]
        else:
            got = c["poll"](ispecs)
            gc = None
        for i in range_constexpr(per):
            if tid + THREADS * i < nw:
                ix = tid + THREADS * i
                fx.ptr_store(
                    got[i][0], c["interq"] + ((ix // 48) * ip_row(c) + ix % 48)
                )
        if const_expr(gc is None):
            gc = c["poll"](cspecs)
        for i in range_constexpr(perc):
            if tid + THREADS * i < nc:
                fx.ptr_store(gc[i][0], c["intsc"] + (tid + THREADS * i))
        gpu.barrier()


def w2_scale(c, e, rgd, st, lane):
    """The e8m0 code of w2 (row e 3584 + rgd 16 + lane % 16, K block 4 st +
    lane / 16) in ``e8m0_shuffle``'s layout (16 codes a row)."""
    row = e * LAT + rgd * ROWS + lane % 16
    idx = scale_index(row, st * 4 + lane // 16, 16)
    w = fx.Int32(
        bo.buffer_load(rsrc(c["args"]["w2s"]), idx // 4, vec_width=1, dtype=T.i32)
    )
    return (w >> ((idx % 4) * 8)) & 0xFF


def w2_scales(c, e, rgd, lane):
    """(layer.OPT_LEAN) ``w2_scale`` for the W2_STEPS steps of a tile with
    two loads, not three: in ``scale_index``'s layout the codes of K blocks
    4 st + lane / 16 for st = 0 and 1 are bytes of one dword. The same codes."""
    row = e * LAT + rgd * ROWS + lane % 16
    idx = [scale_index(row, st * 4 + lane // 16, 16) for st in range(W2_STEPS)]
    r_s = rsrc(c["args"]["w2s"])
    w01 = fx.Int32(bo.buffer_load(r_s, idx[0] // 4, vec_width=1, dtype=T.i32))
    w2 = fx.Int32(bo.buffer_load(r_s, idx[2] // 4, vec_width=1, dtype=T.i32))
    return [
        (w01 >> ((idx[0] % 4) * 8)) & 0xFF,
        (w01 >> ((idx[1] % 4) * 8)) & 0xFF,
        (w2 >> ((idx[2] % 4) * 8)) & 0xFF,
    ]


def _w2_scale_layout_ok():
    """Steps 0 and 1 share a dword for every row and K block (``w2_scales``)."""
    for row in (0, 1, 15, 16, 17, 31, 32, 3583, 3584 * 7 + 16 * 5 + 3):
        for kb in range(4):
            i0, i1 = scale_index(row, kb, 16), scale_index(row, 4 + kb, 16)
            if i0 // 4 != i1 // 4:
                return False
    return True


assert W2_STEPS == 3 and _w2_scale_layout_ok()


def poll_inter(c, pick, kb):
    """A lane's INTER words (3 steps x 4) and ISC codes of ``pick``, polled at
    its use: a slot whose ug tasks are done is multiplied while later slots'
    still run (no wait for all of U)."""
    return c["poll"](
        [
            (c["inter"], pick * 48 + st * 16 + kb * 4 + d, 1)
            for st in range(W2_STEPS)
            for d in range(4)
        ]
        + [(c["isc"], pick * UG_GROUPS + st * 4 + kb, 1) for st in range(W2_STEPS)]
    )


# Adapted from sgl-project/sgl-amd-mono@6888db8 (Apache-2.0),
# kimi_k3/gfx950/stages/moe.py. Use the vLLM row strides and fold.
DOWN_WIN = 3


@traced
def _down_slot(c, tiles, codes, sl, nu):
    """Slot ``sl``'s product (its w2 ``tiles`` and scale ``codes`` a K step)
    against its picks' INTER -> bf16(w acc) a (token, k) in LDS; a slot past
    |U| stores nothing."""
    s, lane = c["S"], c["lane"]
    rt = c["rt"]
    t = fx.min(lane % 16, s - 1)
    kb = lane // 16
    slot = fx.min(sl, nu - 1)
    live = sl < nu
    k = fx.ptr_load(rt["kof"] + (slot * s + t))
    picked = (k >= 0) & (lane % 16 < s)
    pick = t * TOPK + fx.max(k, 0)
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for st in range_constexpr(W2_STEPS):
        bw = fx.Vector(
            fx.ptr_load(
                c["interq"] + (pick * ip_row(c) + st * 16 + kb * 4),
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
        )
        scode = fx.ptr_load(c["intsc"] + (pick * UG_GROUPS + st * 4 + kb))
        bw = fx.Vector.from_elements(
            [picked.select(bw[d], fx.Int32(0)) for d in range(4)], fx.Int32
        )
        sb = picked.select(scode, fx.Int32(UNIT_SCALE))
        acc = mfma_scaled(tiles[st], bw, acc, codes[st], sb, FP4, FP4, 0, 0)
    # lane: rows 4 (lane / 16) + i of token lane % 16
    if live & picked:
        wt = fx.ptr_load(rt["route"] + (t * 2 * TOPK + TOPK + k)).bitcast(fx.Float32)
        for i in range_constexpr(4):
            row = 4 * (lane // 16) + i
            fx.ptr_store(
                bf16_round(acc[i] * wt),
                c["contrib"] + ((t * TOPK + k) * ROWS + row),
            )


DOWN_SLOT_OPS = W2_STEPS + 2  # a slot's operands: its tiles, its two scale words
DOWN_SLOTS = max_u(8) // WAVES  # a wave's slots at most (16)


def _down_slot_issue(c, rgd, nu, sl):
    """Slot ``sl``'s w2 tiles and its two scale words (``w2_scales``'s under
    ``down_sc``, not yet unpacked) for this wave: five loads."""
    lane = c["lane"]
    e = uniform(fx.ptr_load(c["rt"]["expert"] + fx.min(sl, nu - 1)))
    row = e * LAT + rgd * ROWS + lane % 16
    return [
        fp4_tile_load(rsrc(c["args"]["w2"]), e * (LAT * RI // 8), rgd, RI, st, lane * 4)
        for st in range(W2_STEPS)
    ] + [
        fx.Int32(
            bo.buffer_load(
                rsrc(c["args"]["w2s"]),
                scale_index(row, st * 4 + lane // 16, 16) // 4,
                vec_width=1,
                dtype=T.i32,
            )
        )
        for st in (0, 2)
    ]


@traced
def _down_slot_loads(c, rgd, nu, sl, prev):
    """``_down_slot_issue`` of a slot of U, or ``prev``: nothing issued."""
    out = prev
    if uniform(sl) < nu:
        out = _down_slot_issue(c, rgd, nu, sl)
    return out


def down_win_loads(c, rgd, nu):
    """``down_win``: the operands of a wave's first DOWN_WIN slots (wave, wave +
    8, ...), flat (``stage_down_win`` takes them); nothing issued past |U|."""
    zero = [fx.Vector.filled(4, 0, fx.Int32) for _ in range(W2_STEPS)] + [
        fx.Int32(0),
        fx.Int32(0),
    ]
    out = []
    for j in range(DOWN_WIN):
        out += _down_slot_loads(c, rgd, nu, c["wave"] + WAVES * j, zero)
    return out


@traced
def _down_chain(c, rgd, nu, ops, i, stop):
    """A wave's slots i .. stop - 1 (its i-th is slot wave + 8 i; slot i's
    operands are group i % DOWN_WIN of ``ops``): the product, then, on the main
    chain (``stop`` DOWN_SLOTS), the slot DOWN_WIN on issued into the group the
    product freed if U has that slot; if not, the slots still in flight and no
    more loads. Every branch is on the wave's slot count and no two paths join
    before the fold, so each path is a straight line whose products wait for
    their own operands and for nothing issued after them."""
    n = DOWN_SLOT_OPS
    lane = c["lane"]
    if const_expr(i < stop):
        sl = c["wave"] + WAVES * i
        if uniform(sl) < nu:
            g = i % DOWN_WIN
            o = ops[g * n : (g + 1) * n]
            # a code's byte of its word, as ``w2_scale``'s: (step % 2) 2 + rgd % 2
            codes = [
                (
                    o[W2_STEPS + st // 2]
                    >> (
                        (
                            scale_index(rgd * ROWS + lane % 16, st * 4 + lane // 16, 16)
                            % 4
                        )
                        * 8
                    )
                )
                & 0xFF
                for st in range(W2_STEPS)
            ]
            _down_slot(c, o[:W2_STEPS], codes, sl, nu)
            if const_expr(stop == DOWN_SLOTS and i + DOWN_WIN < DOWN_SLOTS):
                if uniform(sl + WAVES * DOWN_WIN) < nu:
                    new = _down_slot_issue(c, rgd, nu, sl + WAVES * DOWN_WIN)
                    _down_chain(
                        c, rgd, nu, ops[: g * n] + new + ops[(g + 1) * n :], i + 1, stop
                    )
                else:
                    _down_chain(c, rgd, nu, ops, i + 1, i + DOWN_WIN)
            else:
                _down_chain(c, rgd, nu, ops, i + 1, stop)


@traced
def stage_down_win(c, rgd, nu, ops0):
    """``stage_down``'s products as a stream (``down_win``; ``ops0``:
    ``down_win_loads``): a wave multiplies its oldest slot in flight and issues
    the slot DOWN_WIN on into the registers that product freed, so it never
    waits for a whole batch, multiplies no slot past |U| and issues nothing
    past it. The same products of the same operands -> ``down_fold``."""
    _down_chain(c, rgd, nu, ops0, 0, DOWN_SLOTS)
    gpu.barrier()
    down_fold(c, rgd)


def down_loads(c, rgd, nt, b0):
    """The w2 tiles and scale codes of a wave's batch from pick tile b0 (tiles
    b0, b0 + 8, ...; past the last, the last's): flat, ``stage_down`` unpacks."""
    lane = c["lane"]
    r_w = rsrc(c["args"]["w2"])
    rt = c["rt"]
    tiles = [fx.min(b0 + WAVES * j, nt - 1) for j in range(down_batch(c))]
    if const_expr(few_rows(c["S"])):
        es = [uniform(fx.ptr_load(rt["expert"] + tl)) for tl in tiles]
    else:
        es = [
            uniform(fx.ptr_load(rt["expert"] + fx.ptr_load(rt["tslot"] + tl)))
            for tl in tiles
        ]
    av = [
        fp4_tile_load(r_w, es[j] * (LAT * RI // 8), rgd, RI, st, lane * 4)
        for j in range(down_batch(c))
        for st in range(W2_STEPS)
    ]
    if c.get("lean", 0) & 1:
        sa = [x for j in range(down_batch(c)) for x in w2_scales(c, es[j], rgd, lane)]
    else:
        sa = [
            w2_scale(c, es[j], rgd, st, lane)
            for j in range(down_batch(c))
            for st in range(W2_STEPS)
        ]
    return av + sa


@traced
def down_tiles(c, rgd, nt, b0, ops):
    """``stage_down``'s batch from pick tile ``b0`` (this wave's tiles b0,
    b0 + 8, ..; ``ops`` their w2 and scale codes): bf16(w acc) a (token, k)
    -> LDS ``contrib``."""
    s, lane = c["S"], c["lane"]
    rt = c["rt"]
    kb = lane // 16
    nbs = down_batch(c) * W2_STEPS
    for j in range_constexpr(down_batch(c)):
        live = (b0 + WAVES * j) < nt
        if const_expr(few_rows(s)):
            # the slot's tile: lane % 16 a token, picked if it has a kof
            tq = fx.min(lane % 16, s - 1)
            kq = fx.ptr_load(rt["kof"] + (fx.min(b0 + WAVES * j, nt - 1) * s + tq))
            picked = (kq >= 0) & (lane % 16 < s)
            t, k = tq, fx.max(kq, 0)
            pick = t * TOPK + k
        else:
            _, p0, cnt = pick_tile(c, fx.min(b0 + WAVES * j, nt - 1))
            picked = lane % 16 < cnt
            pick = fx.ptr_load(rt["order"] + (p0 + fx.min(lane % 16, cnt - 1)))
            # a pick is >= 0: shifts, not signed division
            t, k = pick >> TOPK_BITS, pick & (TOPK - 1)
        if const_expr(not inter_lds(s)):
            got = poll_inter(c, pick, kb)
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        for st in range_constexpr(W2_STEPS):
            if const_expr(inter_lds(s)):
                bw = fx.Vector(
                    fx.ptr_load(
                        c["interq"] + (pick * ip_row(c) + st * 16 + kb * 4),
                        result_type=fx.Vector.make_type(4, fx.Int32),
                    )
                )
                scode = fx.ptr_load(c["intsc"] + (pick * UG_GROUPS + st * 4 + kb))
            else:
                bw = fx.Vector.from_elements(
                    [got[st * 4 + d][0] for d in range(4)], fx.Int32
                )
                scode = got[W2_STEPS * 4 + st][0]
            bw = fx.Vector.from_elements(
                [picked.select(bw[d], fx.Int32(0)) for d in range(4)], fx.Int32
            )
            sb = picked.select(scode, fx.Int32(UNIT_SCALE))
            acc = mfma_scaled(
                ops[j * W2_STEPS + st],
                bw,
                acc,
                ops[nbs + j * W2_STEPS + st],
                sb,
                FP4,
                FP4,
                0,
                0,
            )
        # lane: rows 4 (lane / 16) + i of pick lane % 16
        if live & picked:
            wt = fx.ptr_load(rt["route"] + (t * 2 * TOPK + TOPK + k)).bitcast(
                fx.Float32
            )
            for i in range_constexpr(4):
                row = 4 * (lane // 16) + i
                fx.ptr_store(
                    bf16_round(acc[i] * wt), c["contrib"] + (pick * ROWS + row)
                )


@traced
def stage_down(c, rgd, nt, ops0):
    """Latent rows 16 rgd ..: every pick tile's w2 against its picks (wave w
    the tiles w, w + 8, ...; a batch of DOWN_BATCH in flight, the next issued
    under this one's MFMAs; ``ops0`` the first, issued before INTER was waited
    for) -> bf16(w acc) a (token, k) in LDS -> folded in top-k order with a
    bf16 rounding an add -> every rank's LATR. INTER from LDS (``inter_lds``),
    else a tile's polled at its use."""
    wave = c["wave"]
    step = WAVES * down_batch(c)
    b0 = wave
    ops = ops0
    lean4 = bool(c.get("lean", 0) & 4)
    if const_expr(not lean4):
        while b0 < nt:
            nb = b0 + step
            ops_n = down_loads(c, rgd, nt, fx.min(nb, nt - 1))
            down_tiles(c, rgd, nt, b0, ops)
            b0 = nb
            ops = ops_n
    if const_expr(lean4):
        # (layer.OPT_LEAN) the wave's last batch issues no batch after it
        while b0 + step < nt:
            nb = b0 + step
            ops_n = down_loads(c, rgd, nt, nb)
            down_tiles(c, rgd, nt, b0, ops)
            b0 = nb
            ops = ops_n
        if b0 < nt:
            down_tiles(c, rgd, nt, b0, ops)
    gpu.barrier()
    down_fold(c, rgd)


@traced
def down_fold(c, rgd):
    """``stage_down``'s fold of ``contrib`` (top-k order, a bf16 rounding an
    add) and its LATR stores."""
    s, tid = c["S"], c["tid"]
    n = (ROWS // 2) * s
    for i in range_constexpr((n + THREADS - 1) // THREADS):
        idx = tid + THREADS * i
        if idx < n:
            rp = idx % (ROWS // 2)
            tt = idx // (ROWS // 2)
            y0 = fx.Float32(0.0)
            y1 = fx.Float32(0.0)
            for k in range_constexpr(TOPK):
                at = (tt * TOPK + k) * ROWS + 2 * rp
                y0 = bf16_round(y0 + fx.ptr_load(c["contrib"] + at))
                y1 = bf16_round(y1 + fx.ptr_load(c["contrib"] + (at + 1)))
            if const_expr(sent_on(c, "latr")):
                # (OPT_SENT_LATR) Plain words to the sentinel region
                si = sent_ix(c["rank"], rgd * ROWS + 2 * rp, tt, s, LAT)
                word = sent_word(bf16_pair(y0, y1))
                for p in range_constexpr(TP):
                    put_sent(c["latrs_peer"][p], si, word)
            else:
                for p in range_constexpr(TP):
                    c["put_bf"](
                        c["peer"]["latr"][p],
                        (c["rank"] * s + tt) * LAT + rgd * ROWS + 2 * rp,
                        [y0, y1],
                    )
    gpu.barrier()


# ---------------------------------------------------------------- shared down
@traced
def stage_h(c, t):
    """Token t's shared h = SiTU(g, u) (vLLM's situ_and_mul, bf16) of SGU, once
    -> H; a thread a column pair, its polls in one batch."""
    tid = c["tid"]
    n = SI // 2
    if tid < n:
        got = c["poll"](
            [
                (c["sgu"], (t * 2 * SI) // 2 + tid, 1),
                (c["sgu"], (t * 2 * SI + SI) // 2 + tid, 1),
            ]
        )
        g0, g1 = bf_lo(got[0][0]), bf_hi(got[0][0])
        u0, u1 = bf_lo(got[1][0]), bf_hi(got[1][0])
        c["put_bf"](c["h"], t * SI + 2 * tid, [situ_vllm(g0, u0), situ_vllm(g1, u1)])
    gpu.barrier()


@traced
def load_h(c):
    """H -> LDS rows (for the shared down GEMV), once a CTA."""
    s, tid = c["S"], c["tid"]
    hrow = SI + gemv.LDS_PAD
    n = s * SI // 2
    per = (n + THREADS - 1) // THREADS
    got = c["poll"]([(c["h"], fx.min(tid + THREADS * i, n - 1), 1) for i in range(per)])
    for i in range_constexpr(per):
        pidx = tid + THREADS * i
        t = fx.min(pidx, n - 1) // (SI // 2)
        cp = fx.min(pidx, n - 1) % (SI // 2)
        if pidx < n:
            fx.ptr_store(got[i][0], c["xl"] + (t * hrow + 2 * cp) // 2)
    gpu.barrier()


@traced
def stage_sdown(c, j, ops):
    """Shared down rows 16 j .. (K 768) against h in LDS (``load_h``): bf16
    partial -> SHP (this rank's up columns) or every rank's FINAL."""
    s = c["S"]
    for i, (t0, n) in enumerate(gemv.token_tiles(s)):
        if const_expr(i > 0):
            gpu.barrier()  # the last tile's red read
        sdown_tile(c, j, ops, t0, n)
    if const_expr(not c.get("front_only", False)):
        lo = c["rank"] * UP_TASKS
        mine = (j >= lo) & (j < lo + UP_TASKS)
        if const_expr(c.get("sd_nodrain", False)):
            # (layer.OPT_SD_NODRAIN) only a task the up stage waits on has a
            # flag to put behind its stores (SHP); the others' words are
            # sentinel words (the payload is the flag): no drain
            if mine:
                publish(c["put"], c["shrdy"], j - lo, fx.Int32(1), c["tid"] == 0)
        else:
            publish(
                c["put"],
                c["shrdy"],
                fx.max(fx.min(j - lo, UP_TASKS - 1), 0),
                fx.Int32(1),
                (c["tid"] == 0) & mine,
            )
    gpu.barrier()


@traced
def sdown_tile(c, j, ops, t0, n):
    """``stage_sdown`` for the h rows t0 .. t0 + n."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    hrow = SI + gemv.LDS_PAD
    acc = gemv.mfmas(lane, wave, c["xl"] + t0 * hrow // 2, hrow, SI, n, ops)
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    lo = c["rank"] * UP_TASKS
    mine = (j >= lo) & (j < lo + UP_TASKS)
    if const_expr(c.get("front_only", False)):
        # every column of this rank's partial -> out (`run_sdown_plain`)
        if tid < (ROWS // 2) * n:
            rp = tid % (ROWS // 2)
            tt = t0 + tid // (ROWS // 2)
            w = (
                fx.Vector.from_elements(
                    [
                        bf16_round(row_sum(red, 2 * rp, tid // (ROWS // 2))),
                        bf16_round(row_sum(red, 2 * rp + 1, tid // (ROWS // 2))),
                    ],
                    fx.Float32,
                )
                .to(fx.BFloat16)
                .bitcast(fx.Int32)[0]
            )
            bo.buffer_store(
                w, rsrc(c["args"]["out"]), (tt * HIDDEN + j * ROWS + 2 * rp) // 2
            )
    elif tid < (ROWS // 2) * n:
        rp = tid % (ROWS // 2)
        tl = tid // (ROWS // 2)
        tt = t0 + tl
        v0 = bf16_round(row_sum(red, 2 * rp, tl))
        v1 = bf16_round(row_sum(red, 2 * rp + 1, tl))
        if mine:
            w = (
                fx.Vector.from_elements([v0, v1], fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)[0]
            )
            bo.buffer_store(
                w,
                rsrc(c["shp"]),
                (tt * UP_N + (j - lo) * ROWS + 2 * rp) // 2,
                cache_modifier=CM_DEV,
            )
        else:
            at = (c["rank"] * s + tt) * HIDDEN + j * ROWS + 2 * rp
            if const_expr(sent_on(c, "final")):
                # (OPT_SENT_FINAL) Plain words to the sentinel region
                si = sent_ix(c["rank"], j * ROWS + 2 * rp, tt, s, HIDDEN)
                word = sent_word(bf16_pair(v0, v1))
                if const_expr(fin_two_shot(c)):
                    put_sent(peer_at(c["finals_peer"], j // UP_TASKS), si, word)
                else:
                    for p in range_constexpr(TP):
                        put_sent(c["finals_peer"][p], si, word)
            elif const_expr(fin_two_shot(c)):
                # to the columns' owner only: its up reduces them
                c["put_bf"](peer_at(c["peer"]["final"], j // UP_TASKS), at, [v0, v1])
            else:
                for p in range_constexpr(TP):
                    c["put_bf"](c["peer"]["final"][p], at, [v0, v1])


@traced
def run_sdown(c, bid, w_sd):
    """This rank's 56 shared-down tasks whose columns the up stage adds to (k ->
    row group (k + 56 rank) % 448), on the CTAs past the down tasks: up waits
    on them."""
    load_h(c)
    lo = c["rank"] * UP_TASKS
    if bid >= DOWN_TASKS:
        for k in range(bid - DOWN_TASKS, UP_TASKS, BLOCKS - DOWN_TASKS):
            j = (k + lo) % SD_TASKS
            stage_sdown(c, j, gemv.loads(c["lane"], c["wave"], w_sd, j * ROWS, SI))


@traced
def run_sdown_first(c, bid, w_sd):
    """(OPT_SDOWN_FIRST) ``run_sdown``'s tasks (the up stage polls
    their SHRDY) on CTAs 224 .., each CTA's two tasks' weights issued before H
    is polled, ahead of its ``run_sdown_rest`` tasks (which only the final
    reduce waits on). Placement only: the same tasks, the same arithmetic."""
    lo = c["rank"] * UP_TASKS
    nsd = BLOCKS - DOWN_TASKS  # 32
    if bid >= DOWN_TASKS:
        k0 = bid - DOWN_TASKS
        k1 = fx.min(k0 + nsd, UP_TASKS - 1)
        j0 = (k0 + lo) % SD_TASKS
        j1 = (k1 + lo) % SD_TASKS
        ops0 = gemv.loads(c["lane"], c["wave"], w_sd, j0 * ROWS, SI)
        ops1 = gemv.loads(c["lane"], c["wave"], w_sd, j1 * ROWS, SI)
        load_h(c)
        stage_sdown(c, j0, ops0)
        if k0 + nsd < UP_TASKS:
            stage_sdown(c, j1, ops1)
    assert UP_TASKS <= 2 * (BLOCKS - DOWN_TASKS)


@traced
def run_sdown_rest(c, bid, w_sd):
    """The other 392 shared-down tasks (only the final reduce waits on them), on
    the CTAs past lnorm / up's (84 ..), after their down: off the latent-norm ->
    up critical path."""
    r0 = LN0 + LN_TASKS  # 84: past the lnorm / up CTAs
    if bid >= r0:
        lo = c["rank"] * UP_TASKS
        last = SD_TASKS - 1

        def loads(k):
            j = (fx.min(k, last) + lo) % SD_TASKS
            return gemv.loads(c["lane"], c["wave"], w_sd, j * ROWS, SI)

        # a task's weights issued a task ahead (the first before H is polled)
        k = UP_TASKS + bid - r0
        ops = loads(k)
        load_h(c)
        while k < SD_TASKS:
            kn = k + (BLOCKS - r0)
            ops_n = loads(kn)
            stage_sdown(c, (k + lo) % SD_TASKS, ops)
            k = kn
            ops = ops_n


# ---------------------------------------------------------------- the front only
# (``K2Build.experts`` off: a Kimi-K3.1 wide step's DSA layer, whose routed
# experts and latent tail run as vLLM's ops after the launch)
@traced
def export_front(c, bid):
    """ROUTE -> the top-16 (int32 experts to ``w13``, f32 weights to ``w13s``,
    [S, 16] each, in rank order) and LAT -> the latent rows ([S, LAT] bf16 to
    ``w2``), plain, for vLLM's routed experts after the launch."""
    s, tid, a = c["S"], c["tid"], c["args"]
    j = bid * THREADS + tid
    if j < s * TOPK:
        t, k = j // TOPK, j % TOPK
        got = c["poll"](
            [
                (c["route"], t * 2 * TOPK + k, 1),
                (c["route"], t * 2 * TOPK + TOPK + k, 1),
            ]
        )
        bo.buffer_store(got[0][0], rsrc(a["w13"]), j)
        bo.buffer_store(got[1][0], rsrc(a["w13s"]), j)
    npair = s * LAT // 2
    for i in range_constexpr((npair + BLOCKS * THREADS - 1) // (BLOCKS * THREADS)):
        p = (i * BLOCKS + bid) * THREADS + tid
        if p < npair:
            got = c["poll"]([(c["peer"]["lat_own"], p, 1)])
            bo.buffer_store(got[0][0], rsrc(a["w2"]), p)


@traced
def run_sdown_plain(c, bid, w_sd):
    """Every shared-down task (448 x 16 rows) on the CTAs in turn: this rank's
    bf16 partial of all 7168 columns -> ``out``."""
    ops = gemv.loads(c["lane"], c["wave"], w_sd, fx.min(bid, SD_TASKS - 1) * ROWS, SI)
    load_h(c)
    for k in range_constexpr((SD_TASKS + BLOCKS - 1) // BLOCKS):
        j = bid + BLOCKS * k
        if const_expr(k > 0):
            ops = gemv.loads(
                c["lane"], c["wave"], w_sd, fx.min(j, SD_TASKS - 1) * ROWS, SI
            )
        if j < SD_TASKS:
            stage_sdown(c, j, ops)


# ---------------------------------------------------------------- lnorm / up / reduce
@traced
def stage_lnorm(c, t):
    """Token t's latent row: the ranks' LATR (rank order, fp32 -> bf16; wave w
    the 128-column chunks w, w + 8, ..), a chunk's sum of squares, summed in
    chunk order -> rstd -> bf16(acc rstd w) -> LN row t, LNRDY[t]. The whole
    row on one CTA: no partial sums of squares to exchange."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    a = c["args"]
    nch = (LN_TASKS + WAVES - 1) // WAVES  # a wave's chunks
    js = [fx.min(wave + WAVES * i, LN_TASKS - 1) for i in range(nch)]
    lives = [wave + WAVES * i < LN_TASKS for i in range(nch)]
    cols = [j * 128 + 2 * lane for j in js]
    rw = rsrc(a["ln_w"])
    ws = [
        fx.Float32(fx.BFloat16(bo.buffer_load(rw, col + d, vec_width=1, dtype=T.bf16)))
        for col in cols
        for d in range(2)
    ]
    # every chunk's TP partials in one poll batch
    sidx = [sent_ix(src, col, t, s, LAT) for col in cols for src in range(TP)]
    # a dead chunk is chunk 27's clamped copy: another wave's
    slive = [lives[i] for i in range(nch) for _ in range(TP)]
    if const_expr(sent_on(c, "latr")):
        # (OPT_SENT_LATR) The sentinel words, as [pair] lists;
        # re-armed after the LN rows are out
        got = [
            [w] for w in poll_sent(c["mb"], c["latrs_own"], sidx, slive, rearm=False)
        ]
    else:
        got = c["poll"](
            [
                (c["peer"]["latr_own"], ((src * s + t) * LAT + col) // 2, 1)
                for col in cols
                for src in range(TP)
            ],
            batch=nch * TP,
        )
    tl_stamp(c, 21)
    vals = []
    for i in range_constexpr(nch):
        acc0, acc1 = bf2_f32(got[i * TP][0])
        for src in range_constexpr(1, TP):
            lo, hi = bf2_f32(got[i * TP + src][0])
            acc0 = acc0 + lo
            acc1 = acc1 + hi
        lo, hi = bf16_round(acc0), bf16_round(acc1)
        sq = wave_sum(lo * lo + hi * hi)
        if lives[i] & (lane == 0):
            fx.ptr_store(sq, red + js[i])
        vals.append((lo, hi))
    gpu.barrier()
    tot = fx.ptr_load(red + 0)
    for q in range_constexpr(1, LN_TASKS):
        tot = tot + fx.ptr_load(red + q)
    r = hw_rsq(tot * fx.Float32(1.0 / LAT) + fx.Float32(c["ln_eps"]))
    for i in range_constexpr(nch):
        lo, hi = vals[i]
        y = (
            fx.Vector.from_elements(
                [lo * r * ws[2 * i], hi * r * ws[2 * i + 1]], fx.Float32
            )
            .to(fx.BFloat16)
            .bitcast(fx.Int32)[0]
        )
        if lives[i]:
            bo.buffer_store(
                y, rsrc(c["ln"]), (t * LAT + cols[i]) // 2, cache_modifier=CM_DEV
            )
    publish(c["put"], c["lnrdy"], t, fx.Int32(1), tid == 0)
    tl_stamp(c, 22)
    if const_expr(sent_on(c, "latr")):
        rearm_sent(c["latrs_own"], sidx, slive)
    gpu.barrier()


@traced
def run_lnorm(c, bid):
    """The S latent rows on lnorm CTA bid (LN0 .. LN0 + LN_TASKS), a row a
    round."""
    s = c["S"]
    for rr in range_constexpr((s + LN_TASKS - 1) // LN_TASKS):
        t = bid - LN0 + LN_TASKS * rr
        if t < s:
            stage_lnorm(c, t)


def up_splits(s):
    """Above 16 rows the up tasks split by 16-row token tile (56 CTAs a tile):
    the LN GEMV is MFMA-bound on 56 CTAs."""
    n = gemv.tile_rows(LAT)
    return s // n if s > n and s % n == 0 else 1


@traced
def run_up(c, bid):
    s = c["S"]
    if const_expr(up_splits(s) == 1):
        stage_up(c, bid)
    else:
        stage_up(c, bid % UP_TASKS, bid // UP_TASKS)


@traced
def stage_up(c, j, tile=None):
    """This rank's up rows 16 j .. of its shard (hidden rows 896 rank ..): LN GEMV
    + SHP -> bf16 -> FINAL."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    a = c["args"]
    ops = gemv.loads(lane, wave, a["w_up"], j * ROWS, LAT)
    if const_expr(batch_on(c)):
        # (OPT_BATCH) thread 0's two flags in one poll batch
        if tid == 0:
            c["poll"]([(c["lnrdy"], 0, 1), (c["shrdy"], j, 1)])
        if (tid > 0) & (tid < s):
            c["poll"]([(c["lnrdy"], tid, 1)])
    else:
        if tid < s:
            c["poll"]([(c["lnrdy"], tid, 1)])
        if tid == 0:
            c["poll"]([(c["shrdy"], j, 1)])
    gpu.barrier()
    tl_stamp(c, 23)
    if const_expr(tile is None):
        for t0, n in gemv.token_tiles(s, gemv.tile_rows(LAT)):
            up_tile(c, j, ops, t0, n)
    else:
        n = gemv.tile_rows(LAT)
        up_tile(c, j, ops, tile * n, n)


@traced
def up_tile(c, j, ops, t0, n):
    """``stage_up`` for the LN rows t0 .. t0 + n."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    row0 = c["rank"] * UP_N + j * ROWS  # the hidden column; w_up is the shard
    lrow = LAT + gemv.LDS_PAD
    early_shp = c.get("waits", False)
    if const_expr(early_shp):
        # (layer.OPT_WAITS) the SHP word (SHRDY polled in ``stage_up``) in
        # flight under the LN rows and the MFMAs, not a round trip after them
        shp_w = fx.Int32(0)
        if tid < (ROWS // 2) * n:
            shp_at = (t0 + tid // (ROWS // 2)) * UP_N + j * ROWS
            shp_w = fx.Int32(
                bo.buffer_load(
                    rsrc(c["shp"]),
                    (shp_at + 2 * (tid % (ROWS // 2))) // 2,
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
    gemv.dev_rows_to_lds(tid, c["ln"], LAT, n, c["xl"], lrow, t0=t0)
    acc = gemv.mfmas(lane, wave, c["xl"], lrow, LAT, n, ops)
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    if tid < (ROWS // 2) * n:
        rp = tid % (ROWS // 2)
        tl = tid // (ROWS // 2)
        tt = t0 + tl
        if const_expr(early_shp):
            w = shp_w
        else:
            w = fx.Int32(
                bo.buffer_load(
                    rsrc(c["shp"]),
                    (tt * UP_N + j * ROWS + 2 * rp) // 2,
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
        v0 = bf16_round(bf_lo(w) + row_sum(red, 2 * rp, tl))
        v1 = bf16_round(bf_hi(w) + row_sum(red, 2 * rp + 1, tl))
        at = (c["rank"] * s + tt) * HIDDEN + row0 + 2 * rp
        if const_expr(sent_on(c, "final")):
            # (OPT_SENT_FINAL) The sentinel region; this rank's own word
            # through the region too (rank order, as the tagged pairs)
            col = row0 + 2 * rp
            si = sent_ix(c["rank"], col, tt, s, HIDDEN)
            word = sent_word(bf16_pair(v0, v1))
            if const_expr(fin_two_shot(c)):
                put_sent(c["finals_own"], si, word)
                lo, hi = sent_sum(c, c["finals_own"], col, tt, HIDDEN, rearm=False)
                y = fx.Vector.from_elements([lo, hi], fx.Float32).to(fx.BFloat16)
                bo.buffer_store(
                    y.bitcast(fx.Int32)[0],
                    rsrc(c["args"]["out"]),
                    (tt * HIDDEN + col) // 2,
                )
                word = sent_word(bf16_pair(lo, hi))
                for p in range_constexpr(TP):
                    if p != c["rank"]:
                        put_sent(c["finals_peer"][p], si, word)
                # after this thread's pushes
                rearm_sent(
                    c["finals_own"],
                    [sent_ix(src, col, tt, s, HIDDEN) for src in range(TP)],
                )
            else:
                for p in range_constexpr(TP):
                    put_sent(c["finals_peer"][p], si, word)
        elif const_expr(fin_two_shot(c)):
            # this rank owns the columns: its slot, the ranks' sum in rank order
            # (as ``stage_reduce``) -> out, and to the other ranks' slot [rank]
            c["put_bf"](c["peer"]["final_own"], at, [v0, v1])
            lo, hi = sum_partials(
                c["poll"],
                c["peer"]["final_own"],
                lambda src: ((src * s + tt) * HIDDEN + row0 + 2 * rp) // 2,
                TP,
            )
            y = fx.Vector.from_elements([lo, hi], fx.Float32).to(fx.BFloat16)
            bo.buffer_store(
                y.bitcast(fx.Int32)[0],
                rsrc(c["args"]["out"]),
                (tt * HIDDEN + row0 + 2 * rp) // 2,
            )
            for p in range_constexpr(TP):
                if p != c["rank"]:
                    c["put_bf"](c["peer"]["final"][p], at, [lo, hi])
        else:
            for p in range_constexpr(TP):
                c["put_bf"](c["peer"]["final"][p], at, [v0, v1])
    gpu.barrier()


@traced
def stage_reduce(c, j):
    """Columns 128 j ..: FINAL in rank order -> bf16 out."""
    s, tid = c["S"], c["tid"]
    for i in range_constexpr((s * 64 + THREADS - 1) // THREADS):
        idx = tid + THREADS * i
        # two-shot: the owner's up wrote its columns
        live = idx < s * 64
        if const_expr(fin_two_shot(c)):
            live = live & (j * 128 // UP_N != c["rank"])
        if live:
            if const_expr(sent_on(c, "final")):
                t, cp = sent_item(idx, s)
            else:
                t = idx // 64
                cp = idx % 64
            col = j * 128 + 2 * cp
            if const_expr(sent_on(c, "final") and fin_two_shot(c)):
                # (OPT_SENT_FINAL) The owner's sum in its sentinel
                # slot; every round's words re-armed after the last round
                si = sent_ix(j * 128 // UP_N, col, t, s, HIDDEN)
                lo, hi = bf2_f32(
                    poll_sent(c["mb"], c["finals_own"], [si], rearm=False)[0]
                )
            elif const_expr(sent_on(c, "final")):
                lo, hi = sent_sum(c, c["finals_own"], col, t, HIDDEN, rearm=False)
            elif const_expr(fin_two_shot(c)):
                # the owner's up reduced the columns: its slot [owner]
                at = ((j * 128 // UP_N) * s + t) * HIDDEN + col
                lo, hi = bf2_f32(
                    c["poll"]([(c["peer"]["final_own"], at // 2, 1)])[0][0]
                )
            else:
                lo, hi = sum_partials(
                    c["poll"],
                    c["peer"]["final_own"],
                    lambda src, t=t, col=col: ((src * s + t) * HIDDEN + col) // 2,
                    TP,
                )
            w = (
                fx.Vector.from_elements([lo, hi], fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)[0]
            )
            bo.buffer_store(w, rsrc(c["args"]["out"]), (t * HIDDEN + col) // 2)
    tl_stamp(c, 25)
    if const_expr(sent_on(c, "final")):
        # (OPT_SENT_FINAL) The words every round read, re-armed
        # after the last round's poll (not between the rounds' polls)
        for i in range_constexpr((s * 64 + THREADS - 1) // THREADS):
            idx = tid + THREADS * i
            live = idx < s * 64
            if const_expr(fin_two_shot(c)):
                live = live & (j * 128 // UP_N != c["rank"])
            if live:
                t, cp = sent_item(idx, s)
                col = j * 128 + 2 * cp
                if const_expr(fin_two_shot(c)):
                    rearm_sent(
                        c["finals_own"], [sent_ix(j * 128 // UP_N, col, t, s, HIDDEN)]
                    )
                else:
                    rearm_sent(
                        c["finals_own"],
                        [sent_ix(src, col, t, s, HIDDEN) for src in range(TP)],
                    )
    gpu.barrier()


# ---------------------------------------------------------------- kernel

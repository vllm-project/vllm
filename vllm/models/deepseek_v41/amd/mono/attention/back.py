# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K2 `back`: one DeepSeek-V4.1 attention layer from the rotated query to the
rank's wo_b partial.

One launch a layer and rank, `BLOCKS` x `THREADS`, S rows:

    split   (S x chunks of CK keys): flash-decoding over one chunk of a token's
            keys (K1's key table: top-k compressed rows, then window rows) for
            every head of the rank. The token's q in LDS; each wave one
            (head tile, 16-key tile): its fp8_ds_mla rows loaded once,
            dequantized into its QK operands and kept raw in LDS; QK (bf16
            MFMA), the chunk's max / sum per head, bf16 p in LDS; PV over the
            chunk's raw rows (wave w: dims 64 w ..) -> the chunk's partial
            (bf16) and its (max, sum) per head, published. Over plain fp8
            rows `stage_split_plain` runs the same unit with fp8 MFMAs.
    combine (S x H): a (token, head)'s chunks merged with the sink folded in,
            bf16, inverse GPT-J RoPE of dims 448.., vLLM's MXFP8 of each 32
            -> XO (published)
    wo_a    (G x 1024 / 32, two 16-row tiles): the group's XO rows times wo_a
            -> bf16 -> MXFP8 of the 32 rows -> X8B (published)
    wo_b    (320, 16 rows): X8B times wo_b -> bf16 -> ``out``

Hand-offs are plain device-scope data behind tagged flags (half the bytes of a
tagged pair per value). Adapted from ATOM's V4.1 `attn_post` (K2a), which
reads a bf16 pool and ends in a peer all-reduce.
"""

from dataclasses import dataclass
from typing import cast

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from ..common.arch import GFX942
from ..common.gfx942 import fp8x2_f32, ocp_to_fnuz
from ..common.ops import bf16_pair, fmax
from .device import (
    BLOCKS,
    CM_DEV,
    CM_NT,
    THREADS,
    UNIT_SCALE,
    WAVES,
    Mailbox,
    bf16_round,
    bf_hi,
    bf_lo,
    butterfly,
    clamp_fp8,
    first_task,
    fp8_pack4,
    fp8x8_bf16,
    fresh,
    gload,
    gstore,
    hw_exp2,
    lane_gather,
    ld_f32,
    ld_i32,
    mfma_bf16,
    mfma_scaled,
    mx_code,
    mx_mul,
    pow2,
    rsrc,
    spin_until,
    stamp,
    traced,
    xshfl,
)
from .gemv import RED, gemv_loads, gemv_mfmas, lds_row, row_sum, rows_loads, rows_store
from .plan import (
    COPIES,
    DATA,
    HALF,
    HEAD_DIM,
    HEAD_TILE,
    KEYS,
    NOPE,
    P_SHIFT,
    PLAIN_ROW,
    ROPE,
    ROWS,
    TILE,
    WINDOW,
    WOA_ROWS,
    Dims,
    ardy_tiles,
    back_scratch,
    cdiv,
    fast_copy,
    flag_stride,
    front_end,
    on_copy,
    tile_rows,
    token_tiles,
)

_STREAM = fx.Stream(None)
NEG = -3.4028234663852886e38
LOG2E = 1.4426950408889634
REC = DATA + 8  # a raw record row in LDS: 576 data bytes + 8 scale bytes
Q_ROW = (
    HEAD_DIM // 2 + 4
)  # a q row in LDS (i32 words): 512 bf16 + 16 B, no bank aliasing
P_PAD = 2  # i32 words past a P row: 16 head rows read together hit distinct banks
# wo_a's K order: waves 0..3 / 4..7 take the two 16-row tiles, a contiguous K
# range a wave, summed in wave order
WOA_SPLIT_K = WAVES * ROWS // WOA_ROWS
BACK_POINTS = 16  # start, stage ends, split internals, GEMV internals


@dataclass(frozen=True, slots=True)
class BackBuild:
    tokens: int
    tp: int
    ratio: int  # 0: window only; 1 / 2: top-k over a compressed cache
    timeline: bool = False
    tuned: bool = False  # a tuned build's paths (``layer.MonoBuild.tuned``)
    plain_fp8_kv: bool = False  # plain fp8 KV rows and fp8 q (`stage_split_plain`)
    # the window fits one split chunk: the split unit also combines (no combine)
    fuse: bool = False
    fast: bool = False  # the arch-independent parts of them (gfx942's generic)


def plus(t0, v):
    return v if isinstance(t0, int) and t0 == 0 else v + t0


def head_groups(d: Dims, s: int) -> int:
    """Wave groups a split unit's head tiles are spread over: two (a tile each,
    64-key chunks, twice the units) while the units fit the grid, else one (a
    wave's keys loaded and dequantized once for every head tile)."""
    if GFX942:
        return 1
    return 2 if d.head_tiles == 2 and s * cdiv(KEYS, 64) <= BLOCKS else 1


# gfx942 has 64 KB of LDS a workgroup: a split unit keeps 64 keys' raw records
# (37 KB) instead of 128 (75 KB). Its first 4 waves load and score a 16-key
# tile each. The other 4 compute the same scores and store nothing, and all 8
# share the PV.
SPLIT_KEYS_942 = 64


def chunk_keys(d: Dims, s: int) -> int:
    """A split unit's keys: a 16-key tile a wave of a head group."""
    if GFX942:
        return SPLIT_KEYS_942
    return 16 * (WAVES // head_groups(d, s))


def p_row(d: Dims, s: int) -> int:
    """A P row (one head's chunk of bf16 p) in LDS, i32 words."""
    return chunk_keys(d, s) // 2 + P_PAD


@traced
def publish(c, region, i, stride=0):
    """This CTA's stores visible device-wide, then the flag pair (region, i);
    a tuned build with `stride`: each of its copies, `stride` pairs apart
    (`plan.COPIES`; thread j stores copy j)."""
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if const_expr((c["tuned"] or c.get("fast", False)) and stride):
        if c["tid"] < COPIES:
            c["mb"].put(region, c["tid"] * stride + i, fx.Int32(1))
    elif c["tid"] == 0:
        c["mb"].put(region, i, fx.Int32(1))


@traced
def await_flags(c, region, n, index, sleep=1):
    """Thread u < n polls flag `index(u)`; then the CTA proceeds."""
    tid = c["tid"]
    if tid < n:
        c["mb"].poll([(region, index(fx.min(tid, n - 1)), 1)], sleep=sleep)
    gpu.barrier()


# ---------------------------------------------------------------- keys


def key_val(c, t, k):
    """Token t's key k entry of K1's key table (the slot | 1 << 31 of a
    compressed row, a window slot, or -1)."""
    # a table this launch wrote (``krdy``) is read past the CU's cache
    cm = CM_DEV if const_expr("krdy" in c) else 0
    return ld_i32(c["args"]["kt"], t * KEYS + fx.min(fx.max(k, 0), KEYS - 1), cm)


def key_rec(c, val):
    """(data address, scale address, valid) of a key from its key table entry
    `val` (`key_val`); -1 reads a zero record (scores masked, values zeros)."""
    a, ratio = c["args"], c["ratio"]
    ok = val != fx.Int32(-1)
    slot = ok.select(val & fx.Int32(0x7FFFFFFF), fx.Int32(0))
    is_c = None
    if const_expr(ratio > 0):
        is_c = ok & (val < 0)
        blk = is_c.select(a["comp_block"], a["swa_block"])
        stride = is_c.select(a["comp_stride"], a["swa_stride"])
        base = is_c.select(a["comp"], a["swa"])
    else:
        blk, stride, base = a["swa_block"], a["swa_stride"], a["swa"]
    b = slot // blk
    off = slot % blk
    page = base + fx.Int64(b) * stride
    z = a["zrec"]
    if const_expr(c["plain_fp8_kv"]):
        # a plain row has no scales: the zero record's address stands in
        return ok.select(page + fx.Int64(off * PLAIN_ROW), z), z, ok
    data = ok.select(page + fx.Int64(off * DATA), z)
    sc = ok.select(page + fx.Int64(blk * DATA + off * 8), z + fx.Int64(DATA))
    if const_expr(GFX942):
        return data, sc, ok, is_c
    return data, sc, ok


def records_to_fnuz(nope, scw, is_c):
    """gfx942: a key's loaded record as FNUZ. vLLM's gfx942 window cache holds
    FNUZ records (maximum 224), its compressed cache OCP records (Triton's
    compressor). An OCP record becomes FNUZ by turning -0 bytes (0x80, the
    FNUZ NaN) into 0 and raising each scale code by one (FNUZ bytes stand for
    half the OCP value). `is_c` None: a layer without compressed keys."""
    if const_expr(is_c is None):
        return nope, scw
    fixed = [
        fx.Vector.from_elements(
            [is_c.select(ocp_to_fnuz(v[e]), v[e]) for e in range(4)], fx.Int32
        )
        for v in nope
    ]
    # Bytes 0 .. 6 hold the 7 codes of 64 dims, byte 7 is padding. A code is
    # at most 254, so + 1 never carries into the next byte.
    sc0 = is_c.select(scw[0] + fx.Int32(0x01010101), scw[0])
    sc1 = is_c.select(scw[1] + fx.Int32(0x00010101), scw[1])
    return fixed, fx.Vector.from_elements([sc0, sc1], fx.Int32)


def _scale_byte(scw, blk64):
    return (scw[blk64 // 4] >> (blk64 % 4 * 8)) & 0xFF


def _fp8_pair_f32(word, scale, hi):
    if const_expr(GFX942):
        a, b = fp8x2_f32(word, hi)
        return [a * scale, b * scale]
    v = rocdl.cvt_scalef32_pk_f32_fp8(
        fx.Vector.make_type(2, fx.Float32),
        as_ir_value(fx.Int32(word)),
        as_ir_value(fx.Float32(scale)),
        hi,
    )
    v = fx.Vector(v)
    return [v[0], v[1]]


# ---------------------------------------------------------------- split


def owned(cond, owner):
    """`cond`, and on gfx942 also whether this wave owns its key tile's
    stores (`owner`, None when every wave does)."""
    return cond if owner is None else cond & owner


@traced
def split_head(c, unit):
    """`stage_split`'s first loads: (key count, the key table entry, q of every
    head), independent of the launch's epoch."""
    tid, lane, wave, d, s = c["tid"], c["lane"], c["wave"], c["d"], c["S"]
    a = c["args"]
    nchunk = c["nchunk"]
    t = unit // nchunk
    ch = unit % nchunk
    ck = chunk_keys(d, s)
    nkt = ck // 16
    kt = wave % nkt
    r16 = lane % 16
    k0 = ch * ck
    if const_expr("krdy" in c):
        await_flags(c, c["krdy"], 1, lambda u: t)
    # the key count, this lane's key and q: independent loads, out together
    # (the key table holds -1 past a token's keys)
    kv_len = ld_i32(a["klen"], t, CM_DEV if const_expr("krdy" in c) else 0)
    val = key_val(c, t, k0 + kt * 16 + r16)
    # q: bf16 rows, plain e4m3 rows ([H x 512] bytes, `front.stage_wqb`)
    qb = 1 if c["plain_fp8_kv"] else 2  # q's bytes a dim
    qrow = d.heads * HEAD_DIM * qb // 16
    qv = []
    for i in range_constexpr(cdiv(qrow, THREADS)):
        u = fresh(tid) + THREADS * i
        qv.append(
            fx.Vector(
                bo.buffer_load(
                    rsrc(a["q"]),
                    (t * d.q_rows) * qb // 4 + fx.min(u, qrow - 1) * 4,
                    vec_width=4,
                    dtype=T.i32,
                )
            )
        )
    return kv_len, val, qv


def split_rows(c, unit, head):
    """`stage_split_plain`'s key rows (8 x 16 B a lane) from `split_head`'s
    entry: (valid, rows). A `unit` past the last loads the zero record."""
    lane, d, s = c["lane"], c["d"], c["S"]
    kv_len, val, _ = head
    nchunk = c["nchunk"]
    n_split = s * nchunk
    ch = fx.min(unit, n_split - 1) % nchunk
    data, _, okv = key_rec(c, val)
    mine = (unit < n_split) & (ch * chunk_keys(d, s) < kv_len)
    data = mine.select(data, c["args"]["zrec"])
    g = lane // 16
    rows = [gload(data + fx.Int64(64 * c8 + 16 * g), words=4) for c8 in range(8)]
    return okv, rows


@traced
def stage_split(c, unit, pre=None):
    """Flash-decoding over chunk `unit % nchunk` of token `unit // nchunk`,
    every head of the rank -> the chunk's partial and (max, sum) per head. Wave
    (head group hg, key tile kt): keys 16 kt .. of the chunk (loaded and
    dequantized once) against the group's head tiles; then dims 64 w .. of the
    PV over every key and head. `pre`: the first loads (`split_head`)."""
    tid, lane, wave, d, s = c["tid"], c["lane"], c["wave"], c["d"], c["S"]
    a, sl = c["args"], c["sl"]
    nchunk = c["nchunk"]
    t = unit // nchunk
    ch = unit % nchunk
    ck = chunk_keys(d, s)
    ngrp = head_groups(d, s)
    nkt = ck // 16  # 16-key tiles a chunk
    nht = d.head_tiles // ngrp  # head tiles a wave
    hgi = wave // nkt
    kt = wave % nkt
    g = lane // 16
    r16 = lane % 16
    k0 = ch * ck
    if const_expr(GFX942):
        # gfx942 issues its first loads here (not via `split_head`)
        assert pre is None
        if const_expr("krdy" in c):
            await_flags(c, c["krdy"], 1, lambda u: t)
        # the key count, this lane's key and q: independent loads, out together
        # (the key table holds -1 past a token's keys)
        kv_len = ld_i32(a["klen"], t, CM_DEV if const_expr("krdy" in c) else 0)
        key = k0 + kt * 16 + r16
        data, sc, okv, is_c = key_rec(c, key_val(c, t, key))
        # Waves past the chunk's key tiles redo a tile's scores and store
        # nothing (``SPLIT_KEYS_942``). The head tile is not wave dependent.
        owner = hgi == 0
        hgi = 0
        qrow = d.heads * HEAD_DIM // 8
        qv = []
        for i in range_constexpr(cdiv(qrow, THREADS)):
            u = fresh(tid) + THREADS * i
            qv.append(
                fx.Vector(
                    bo.buffer_load(
                        rsrc(a["q"]),
                        (t * d.q_rows) // 2 + fx.min(u, qrow - 1) * 4,
                        vec_width=4,
                        dtype=T.i32,
                    )
                )
            )
    else:
        kv_len, val, qv = split_head(c, unit) if pre is None else pre
        assert not c["fuse"] or ck >= WINDOW, "the unit's chunk holds the window"
        if const_expr(c["fuse"]):
            fused_in = fuse_loads(c, t)
        qrow = d.heads * HEAD_DIM // 8
        key = k0 + kt * 16 + r16
        data, sc, okv = key_rec(c, val)
        owner = None
    if k0 < kv_len:
        own = const_expr(owner is None) or owner
        # The waves past the chunk's key tiles (``SPLIT_KEYS_942``) do only
        # the PV below: they skip a tile's record loads, QK and P, which the
        # owning waves already compute and store. ``svs`` crosses the barrier
        # for the P store.
        svs = [[fx.Float32(0.0) for _ in range(4)] for _ in range(nht)]
        # a carried exemplar for the owning branch's validity masks
        valid = [fx.Int32(0) != fx.Int32(0) for _ in range(4)]
        z4 = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)
        z2 = fx.Vector.from_elements([fx.Int32(0)] * 2, fx.Int32)
        scw = z2
        nope = [z4 for _ in range(NOPE // 64)]
        rope = [z4 for _ in range(ROPE // 32)]
        if own:
            # a key's 448 e4m3 as 7 x 16 B (lane g: dims 64 c + 16 g ..), its 64
            # bf16 rope dims as 2 x 16 B (32 c + 8 g ..), its 7 scale bytes
            scw = gload(sc, words=2)
            nope = [
                gload(data + fx.Int64(64 * c4 + 16 * g), words=4)
                for c4 in range(NOPE // 64)
            ]
            rope = [
                gload(data + fx.Int64(NOPE + (cc * 32 + 8 * g) * 2), words=4)
                for cc in range(ROPE // 32)
            ]
            if const_expr(GFX942):
                nope, scw = records_to_fnuz(nope, scw, is_c)
            # the raw rows to LDS for the PV (head group 0's waves)
            if hgi == 0 if owner is None else owner:
                rawb = sl["raw"] + (kt * 16 + r16) * (REC // 4)
                for c4 in range_constexpr(NOPE // 64):
                    fx.ptr_store(nope[c4], rawb + (64 * c4 + 16 * g) // 4)
                for cc in range_constexpr(ROPE // 32):
                    fx.ptr_store(rope[cc], rawb + (NOPE + (cc * 32 + 8 * g) * 2) // 4)
                if g == 0:
                    fx.ptr_store(scw, rawb + DATA // 4)
        # q of every head into LDS (bf16 rows of 512 + pad), 16 B a thread:
        # all 512 threads store it, every wave (the loop is over the CTA)
        for i in range_constexpr(cdiv(qrow, THREADS)):
            u = fresh(tid) + THREADS * i
            if u < qrow:
                fx.ptr_store(
                    qv[i],
                    sl["q"]
                    + (u // (HEAD_DIM // 8)) * Q_ROW
                    + (u % (HEAD_DIM // 8)) * 4,
                )
        gpu.barrier()
        stamp(c, 5)
        st = sl["st"]
        lst = st + d.heads_pad * nkt
        if own:
            # QK: A = the keys (dequantized once), B = q of a head tile (LDS); the
            # contraction's 32-dim chunk 2 c + h of the nope dims is {64 c + 16 g +
            # 8 h ..} (lane g's 16 B load), q read in the same order
            scale = fx.Int32(a["qk_scale"]).bitcast(fx.Float32)
            accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(nht)]
            if const_expr(nht == 1):
                # the whole QK's q operands issued up front so their latency
                # sits behind the first MFMA (width 6 v32 promoted)
                qb = sl["q"] + (hgi * HEAD_TILE + r16) * Q_ROW
                qws = [
                    fx.Vector(
                        fx.ptr_load(
                            qb + 32 * c4 + 8 * g + 4 * h2,
                            result_type=fx.Vector.make_type(4, fx.Int32),
                        )
                    )
                    for c4 in range_constexpr(NOPE // 64)
                    for h2 in range_constexpr(2)
                ] + [
                    fx.Vector(
                        fx.ptr_load(
                            qb + (NOPE + cc * 32 + 8 * g) // 2,
                            result_type=fx.Vector.make_type(4, fx.Int32),
                        )
                    )
                    for cc in range_constexpr(ROPE // 32)
                ]
                qi = 0
                for c4 in range_constexpr(NOPE // 64):
                    ksc = pow2(_scale_byte(scw, c4))
                    for h2 in range_constexpr(2):
                        kw = fp8x8_bf16(
                            nope[c4][2 * h2], nope[c4][2 * h2 + 1], ksc
                        ).bitcast(fx.BFloat16)
                        accs[0] = mfma_bf16(kw, qws[qi].bitcast(fx.BFloat16), accs[0])
                        qi += 1
                for cc in range_constexpr(ROPE // 32):
                    kw = rope[cc].bitcast(fx.BFloat16)
                    accs[0] = mfma_bf16(kw, qws[qi].bitcast(fx.BFloat16), accs[0])
                    qi += 1
            else:
                for c4 in range_constexpr(NOPE // 64):
                    ksc = pow2(_scale_byte(scw, c4))
                    for h2 in range_constexpr(2):
                        kw = fp8x8_bf16(
                            nope[c4][2 * h2], nope[c4][2 * h2 + 1], ksc
                        ).bitcast(fx.BFloat16)
                        for ht in range_constexpr(nht):
                            qb = sl["q"] + ((hgi * nht + ht) * HEAD_TILE + r16) * Q_ROW
                            qw = fx.Vector(
                                fx.ptr_load(
                                    qb + 32 * c4 + 8 * g + 4 * h2,
                                    result_type=fx.Vector.make_type(4, fx.Int32),
                                )
                            )
                            accs[ht] = mfma_bf16(kw, qw.bitcast(fx.BFloat16), accs[ht])
                for cc in range_constexpr(ROPE // 32):
                    kw = rope[cc].bitcast(fx.BFloat16)
                    for ht in range_constexpr(nht):
                        qb = sl["q"] + ((hgi * nht + ht) * HEAD_TILE + r16) * Q_ROW
                        qw = fx.Vector(
                            fx.ptr_load(
                                qb + (NOPE + cc * 32 + 8 * g) // 2,
                                result_type=fx.Vector.make_type(4, fx.Int32),
                            )
                        )
                        accs[ht] = mfma_bf16(kw, qw.bitcast(fx.BFloat16), accs[ht])
            # scores of keys 4 g + i (C rows), head r16 of a tile (C column)
            ok = (key < kv_len) & okv
            okw = ok.select(fx.Int32(1), fx.Int32(0))
            valid = [lane_gather(okw, 4 * g + i) != 0 for i in range(4)]
            svs = []
            for ht in range_constexpr(nht):
                sv = [
                    fx.Float32(valid[i].select(accs[ht][i] * scale, fx.Float32(NEG)))
                    for i in range(4)
                ]
                mw = butterfly(
                    fmax(fmax(sv[0], sv[1]), fmax(sv[2], sv[3])), (32, 16), fmax
                )
                if owned(g == 0, owner):
                    fx.ptr_store(
                        mw, st + ((hgi * nht + ht) * nkt + kt) * HEAD_TILE + r16
                    )
                svs.append(sv)
        gpu.barrier()
        if own:
            for ht in range_constexpr(nht):
                hti = hgi * nht + ht
                m = fx.ptr_load(st + (hti * nkt) * HEAD_TILE + r16)
                for j in range_constexpr(1, nkt):
                    m = fmax(m, fx.ptr_load(st + (hti * nkt + j) * HEAD_TILE + r16))
                sv = svs[ht]
                p = [
                    fx.Float32(valid[i].select(hw_exp2(sv[i] - m), fx.Float32(0.0)))
                    for i in range(4)
                ]
                lw = (p[0] + p[2]) + (p[1] + p[3])
                lw = lw + xshfl(lw, 32)
                lw = lw + xshfl(lw, 16)
                pw = (
                    fx.Vector.from_elements(p, fx.Float32)
                    .to(fx.BFloat16)
                    .bitcast(fx.Int32)
                )
                pbase = (
                    sl["p"]
                    + (hti * HEAD_TILE + r16) * p_row(d, s)
                    + (kt * 16 + 4 * g) // 2
                )
                pw2 = fx.Vector.from_elements([pw[0], pw[1]], fx.Int32)
                fx.ptr_store(pw2, pbase)
                if owned(g == 0, owner):
                    fx.ptr_store(lw, lst + (hti * nkt + kt) * HEAD_TILE + r16)
        gpu.barrier()
        # chunk stats: (max, sum) per head
        if tid < d.heads:
            hts = tid // HEAD_TILE
            hr = tid % HEAD_TILE
            mm = fx.ptr_load(st + (hts * nkt) * HEAD_TILE + hr)
            ll = fx.ptr_load(lst + (hts * nkt) * HEAD_TILE + hr)
            for j in range_constexpr(1, nkt):
                mm = fmax(mm, fx.ptr_load(st + (hts * nkt + j) * HEAD_TILE + hr))
                ll = ll + fx.ptr_load(lst + (hts * nkt + j) * HEAD_TILE + hr)
            if const_expr(c["fuse"]):
                fx.ptr_store(mm, st + (hts * nkt) * HEAD_TILE + hr)
                fx.ptr_store(ll, lst + (hts * nkt) * HEAD_TILE + hr)
            else:
                bo.buffer_store(
                    fx.Vector.from_elements([mm, ll], fx.Float32),
                    rsrc(c["pstat"]),
                    ((t * nchunk + ch) * d.heads + tid) * 2,
                    cache_modifier=CM_DEV,
                )
        # PV: wave w dims 64 w + 4 r16 + dt (dt = 0..3: one LDS word holds the
        # four of a key); the rope wave (dims 448..) reads bf16 pairs. Lane
        # (r16, g) takes keys 4 g + j of a 16-key tile: A[dim][key]
        is_rope = wave == WAVES - 1
        dbase = 64 * wave
        sh = (wave % 4) * 8
        accs = [
            [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(4)]
            for _ in range(d.head_tiles)
        ]
        for kt2 in range_constexpr(nkt):
            rb0 = sl["raw"] + (kt2 * 16 + 4 * g) * (REC // 4)
            vv = fx.Vector.filled(16, 0.0, fx.Float32)  # [dt][j]
            if is_rope:
                rv = []
                for j in range_constexpr(4):
                    rw = fx.Vector(
                        fx.ptr_load(
                            rb0 + j * (REC // 4) + (NOPE + 8 * r16) // 4,
                            result_type=fx.Vector.make_type(2, fx.Int32),
                        )
                    )
                    rv.append([bf_lo(rw[0]), bf_hi(rw[0]), bf_lo(rw[1]), bf_hi(rw[1])])
                vv = fx.Vector.from_elements(
                    [rv[j][dt] for dt in range(4) for j in range(4)], fx.Float32
                )
            else:
                nv = []
                for j in range_constexpr(4):
                    rb = rb0 + j * (REC // 4)
                    w = fx.Int32(fx.ptr_load(rb + (dbase + 4 * r16) // 4))
                    scb = fx.Int32(fx.ptr_load(rb + DATA // 4 + wave // 4))
                    scl = pow2((scb >> sh) & 0xFF)
                    nv.append(
                        _fp8_pair_f32(w, scl, False) + _fp8_pair_f32(w, scl, True)
                    )
                vv = fx.Vector.from_elements(
                    [nv[j][dt] for dt in range(4) for j in range(4)], fx.Float32
                )
            for ht2 in range_constexpr(d.head_tiles):
                pb = fx.Vector(
                    fx.ptr_load(
                        sl["p"]
                        + (ht2 * HEAD_TILE + r16) * p_row(d, s)
                        + (kt2 * 16 + 4 * g) // 2,
                        result_type=fx.Vector.make_type(2, fx.Int32),
                    )
                ).bitcast(fx.Int16)
                for dt in range_constexpr(4):
                    av = (
                        fx.Vector.from_elements(
                            [vv[dt * 4 + j] for j in range(4)], fx.Float32
                        )
                        .to(fx.BFloat16)
                        .bitcast(fx.Int16)
                    )
                    accs[ht2][dt] = fx.Vector(
                        rocdl.mfma_f32_16x16x16bf16_1k(
                            T.vec(4, T.f32), [av, pb, accs[ht2][dt]]
                        )
                    )
        stamp(c, 6)
        if const_expr(c["fuse"]):
            gpu.barrier()
            fuse_finish(c, t, accs, nkt, fused_in)
        else:
            store_partial(c, accs, t, ch, dbase, g, r16)
            publish(c, c["srdy"], t * nchunk + ch)
        stamp(c, 7)
    else:
        if const_expr(c["fuse"]):  # noqa: SIM102 (a build-time and a run-time test)
            # a token without keys: the combine of no live chunk
            if ch == 0:
                for hg in range_constexpr(d.heads // COMB_HEADS):
                    stage_combine(c, t * (d.heads // COMB_HEADS) + hg)


@traced
def store_partial(c, accs, t, ch, dbase, g, r16):
    """A split unit's PV accumulators -> its bf16 partial.

    `partial[t][ch][head][dim]` bf16: lane (r16, g) holds C rows 4 g + i ->
    dims 64 w + 16 g + 4 i + dt of head ht2 * 16 + r16: 32 contiguous
    bytes, two 16 B stores (4 lanes fill a 128 B line). Tuned / fast (whole
    head tiles), whole 64 B sectors: store j of lane g takes dims 32 j + 8 g ..
    from lane 2 j + g // 2 of its row (its words 4 (g % 2) ..)"""
    d, nchunk = c["d"], c["nchunk"]
    sector = c["tuned"] or (c.get("fast", False) and d.heads == d.heads_pad)
    if const_expr(sector):
        odd = (g % 2) == 1
    for ht2 in range_constexpr(d.head_tiles):
        hh = ht2 * HEAD_TILE + r16
        words = []
        for i in range_constexpr(4):
            v4 = fx.Vector.from_elements(
                [accs[ht2][dt][i] for dt in range(4)], fx.Float32
            )
            w2 = v4.to(fx.BFloat16).bitcast(fx.Int32)
            words += [w2[0], w2[1]]
        if const_expr(sector):
            row = ((t * nchunk + ch) * d.heads + hh) * HEAD_DIM + dbase
            for j in range_constexpr(2):
                src = r16 + 16 * (2 * j + g // 2)
                out = [
                    odd.select(
                        lane_gather(words[4 + e], src), lane_gather(words[e], src)
                    )
                    for e in range(4)
                ]

                def store_row(out=out, at=(row + 32 * j + 8 * g) // 2):
                    bo.buffer_store(
                        fx.Vector.from_elements(out, fx.Int32),
                        rsrc(c["part"]),
                        at,
                        cache_modifier=CM_DEV,
                    )

                if const_expr(d.heads < d.heads_pad):
                    # TP8: padded head rows would overwrite the next chunk's rows
                    if hh < d.heads:
                        store_row()
                else:
                    store_row()
            continue
        off = (((t * nchunk + ch) * d.heads + hh) * HEAD_DIM + dbase + 16 * g) // 2

        def store_part(off=off, words=words):
            for hlf in range_constexpr(2):
                bo.buffer_store(
                    fx.Vector.from_elements(words[4 * hlf : 4 * hlf + 4], fx.Int32),
                    rsrc(c["part"]),
                    off + 4 * hlf,
                    cache_modifier=CM_DEV,
                )

        if const_expr(d.heads < d.heads_pad):
            # TP8: the padded columns of the head tile are not stored
            if hh < d.heads:
                store_part()
        else:
            store_part()


# ---------------------------------------------------------------- split, plain fp8

# A plain row in LDS: 512 bytes + 16 B, so 16 B stores stay aligned
REC_PLAIN = PLAIN_ROW + 16
Q_ROW_PLAIN = HEAD_DIM // 4 + 4  # an fp8 q row in LDS (i32 words): 512 B + 16 B
P_PAD_PLAIN = 4  # i32 words past an fp8 P row: rows stay 16 B aligned


def p_row_plain(d: Dims, s: int) -> int:
    """An fp8 P row (one head's chunk of e4m3 p) in LDS, i32 words."""
    return chunk_keys(d, s) // 4 + P_PAD_PLAIN


def byte_column(ws, b):
    """Byte `b` of each of four words, as one word (word i's byte -> byte i)."""
    out = (ws[0] >> (8 * b)) & 0xFF
    for i in range(1, 4):
        out = out | (((ws[i] >> (8 * b)) & 0xFF) << (8 * i))
    return out


@traced
def stage_split_plain(c, unit, pre=None, rows=None):
    """`stage_split` over plain fp8 rows, with fp8 MFMAs throughout (the
    scheme of aiter's Gluon `sparse_mla_fp8`): QK as e4m3 q x e4m3 keys, P
    scaled by 2^P_SHIFT and quantized to e4m3, PV as e4m3 P x e4m3 values,
    every 128-key step one 16x16x128 scaled MFMA at unit scales. A unit knows
    its chunk's exact max before it exponentiates (no lazy rescale), so the
    chunk's largest p is e4m3's largest value. The published max is the
    chunk's less P_SHIFT, which makes the combine's merge undo the scaling;
    the cache's per-tensor scale is applied to the scores here and to the
    values in the combine. `pre` (`split_head`), `rows` (`split_rows`): the
    first loads, issued by the caller."""
    tid, lane, wave, d, s = c["tid"], c["lane"], c["wave"], c["d"], c["S"]
    a, sl = c["args"], c["sl"]
    nchunk = c["nchunk"]
    t = unit // nchunk
    ch = unit % nchunk
    ck = chunk_keys(d, s)
    ngrp = head_groups(d, s)
    nkt = ck // 16  # 16-key tiles a chunk
    nht = d.head_tiles // ngrp  # head tiles a wave
    hgi = wave // nkt
    kt = wave % nkt
    g = lane // 16
    r16 = lane % 16
    k0 = ch * ck
    prow = p_row_plain(d, s)
    kv_len, val, qv = split_head(c, unit) if pre is None else pre
    assert not c["fuse"] or ck >= WINDOW, "the unit's chunk holds the window"
    if const_expr(c["fuse"]):
        fused_in = fuse_loads(c, t)
    # the token's e4m3 q, every head: [H x 512] bytes (`front.stage_wqb`)
    qrow = d.heads * HEAD_DIM // 16
    key = k0 + kt * 16 + r16
    if const_expr(rows is not None):
        okv, early = cast(tuple, rows)
    else:
        data, _, okv = key_rec(c, val)
    kscale = ld_f32(a["kv_scale"], 0)
    qscale = ld_f32(a["q_scale"], 0)
    if k0 < kv_len:
        # a key's 512 e4m3 as 8 x 16 B, lane g: dims 64 c + 16 g .. -- for the
        # 128-dim step i, chunks 2 i and 2 i + 1 are the scaled MFMA's operand
        if const_expr(rows is not None):
            kv = early
        else:
            kv = [gload(data + fx.Int64(64 * c8 + 16 * g), words=4) for c8 in range(8)]
        for i in range_constexpr(cdiv(qrow, THREADS)):
            u = fresh(tid) + THREADS * i
            if u < qrow:
                fx.ptr_store(
                    qv[i],
                    sl["q"]
                    + (u // (HEAD_DIM // 16)) * Q_ROW_PLAIN
                    + (u % (HEAD_DIM // 16)) * 4,
                )
        # the raw rows to LDS for the PV (head group 0's waves)
        if hgi == 0:
            rawb = sl["raw"] + (kt * 16 + r16) * (REC_PLAIN // 4)
            for c8 in range_constexpr(8):
                fx.ptr_store(kv[c8], rawb + (64 * c8 + 16 * g) // 4)
        gpu.barrier()
        stamp(c, 5)
        # QK: A = the keys straight from their loads, B = q of a head tile
        scale = fx.Int32(a["qk_scale"]).bitcast(fx.Float32) * (qscale * kscale)
        unit_sc = fx.Int32(UNIT_SCALE)
        st = sl["st"]
        accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(nht)]
        for i in range_constexpr(HEAD_DIM // 128):
            kw = fx.Vector.from_elements(
                [kv[2 * i][e] for e in range(4)] + [kv[2 * i + 1][e] for e in range(4)],
                fx.Int32,
            )
            for ht in range_constexpr(nht):
                qb = sl["q"] + ((hgi * nht + ht) * HEAD_TILE + r16) * Q_ROW_PLAIN
                lo, hi = (
                    fx.Vector(
                        fx.ptr_load(
                            qb + 32 * i + 16 * h + 4 * g,
                            result_type=fx.Vector.make_type(4, fx.Int32),
                        )
                    )
                    for h in range(2)
                )
                qw = fx.Vector.from_elements(
                    [lo[e] for e in range(4)] + [hi[e] for e in range(4)], fx.Int32
                )
                accs[ht] = mfma_scaled(kw, qw, accs[ht], unit_sc, unit_sc)
        # scores of keys 4 g + i (C rows), head r16 of a tile (C column)
        ok = (key < kv_len) & okv
        okw = ok.select(fx.Int32(1), fx.Int32(0))
        valid = [lane_gather(okw, 4 * g + i) != 0 for i in range(4)]
        svs = []
        for ht in range_constexpr(nht):
            sv = [
                fx.Float32(valid[i].select(accs[ht][i] * scale, fx.Float32(NEG)))
                for i in range(4)
            ]
            mw = butterfly(
                fx.max(fx.max(sv[0], sv[1]), fx.max(sv[2], sv[3])), (32, 16), fx.max
            )
            if g == 0:
                fx.ptr_store(mw, st + ((hgi * nht + ht) * nkt + kt) * HEAD_TILE + r16)
            svs.append(sv)
        gpu.barrier()
        lst = st + d.heads_pad * nkt
        for ht in range_constexpr(nht):
            hti = hgi * nht + ht
            m = fx.ptr_load(st + (hti * nkt) * HEAD_TILE + r16)
            for j in range_constexpr(1, nkt):
                m = fx.max(m, fx.ptr_load(st + (hti * nkt + j) * HEAD_TILE + r16))
            ms = m - fx.Float32(P_SHIFT)
            sv = svs[ht]
            p = [
                fx.Float32(valid[i].select(hw_exp2(sv[i] - ms), fx.Float32(0.0)))
                for i in range(4)
            ]
            lw = (p[0] + p[2]) + (p[1] + p[3])
            lw = lw + xshfl(lw, 32)
            lw = lw + xshfl(lw, 16)
            # keys 16 kt + 4 g .. + 3 of head r16: one word of the fp8 P row
            fx.ptr_store(
                fp8_pack4(*[clamp_fp8(v) for v in p]),
                sl["p"] + (hti * HEAD_TILE + r16) * prow + 4 * kt + g,
            )
            if g == 0:
                fx.ptr_store(lw, lst + (hti * nkt + kt) * HEAD_TILE + r16)
        gpu.barrier()
        # chunk stats: (max less P_SHIFT, sum of the scaled p) per head
        if tid < d.heads:
            hts = tid // HEAD_TILE
            hr = tid % HEAD_TILE
            mm = fx.ptr_load(st + (hts * nkt) * HEAD_TILE + hr)
            ll = fx.ptr_load(lst + (hts * nkt) * HEAD_TILE + hr)
            for j in range_constexpr(1, nkt):
                mm = fx.max(mm, fx.ptr_load(st + (hts * nkt + j) * HEAD_TILE + hr))
                ll = ll + fx.ptr_load(lst + (hts * nkt + j) * HEAD_TILE + hr)
            mm = mm - fx.Float32(P_SHIFT)
            if const_expr(c["fuse"]):
                fx.ptr_store(mm, st + (hts * nkt) * HEAD_TILE + hr)
                fx.ptr_store(ll, lst + (hts * nkt) * HEAD_TILE + hr)
            else:
                bo.buffer_store(
                    fx.Vector.from_elements([mm, ll], fx.Float32),
                    rsrc(c["pstat"]),
                    ((t * nchunk + ch) * d.heads + tid) * 2,
                    cache_modifier=CM_DEV,
                )
        # PV: wave w dims 64 w + 4 r16 + dt (dt = 0..3: one LDS word holds the
        # four of a key). A = V^T, row = a dim: lane (r16, g) takes keys
        # 16 g + j and 64 + 16 g + j (j < 16) of the chunk, the scaled MFMA's
        # K order, as bytes gathered from the keys' words; B = the P rows'
        # same bytes. A 64-key chunk leaves the upper 64 keys zero.
        dbase = 64 * wave
        halves = ck // 64
        vw = [
            fx.Int32(
                fx.ptr_load(
                    sl["raw"]
                    + (64 * h + 16 * g + j) * (REC_PLAIN // 4)
                    + (dbase + 4 * r16) // 4
                )
            )
            for h in range(halves)
            for j in range(16)
        ]
        zero = fx.Int32(0)
        av = []
        for dt in range_constexpr(4):
            cols = [byte_column(vw[4 * m : 4 * m + 4], dt) for m in range(4 * halves)]
            av.append(
                fx.Vector.from_elements(cols + [zero] * (8 - len(cols)), fx.Int32)
            )
        accs = [
            [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(4)]
            for _ in range(d.head_tiles)
        ]
        for ht2 in range_constexpr(d.head_tiles):
            pb = sl["p"] + (ht2 * HEAD_TILE + r16) * prow
            pw = []
            for h in range_constexpr(halves):
                v = fx.Vector(
                    fx.ptr_load(
                        pb + 16 * h + 4 * g,
                        result_type=fx.Vector.make_type(4, fx.Int32),
                    )
                )
                pw += [v[e] for e in range(4)]
            pv = fx.Vector.from_elements(pw + [zero] * (8 - len(pw)), fx.Int32)
            for dt in range_constexpr(4):
                accs[ht2][dt] = mfma_scaled(av[dt], pv, accs[ht2][dt], unit_sc, unit_sc)
        stamp(c, 6)
        if const_expr(c["fuse"]):
            gpu.barrier()
            fuse_finish(c, t, accs, nkt, fused_in)
        else:
            store_partial(c, accs, t, ch, dbase, g, r16)
            publish(c, c["srdy"], t * nchunk + ch)
        stamp(c, 7)
    else:
        if const_expr(c["fuse"]):  # noqa: SIM102 (a build-time and a run-time test)
            # a token without keys: the combine of no live chunk
            if ch == 0:
                for hg in range_constexpr(d.heads // COMB_HEADS):
                    stage_combine(c, t * (d.heads // COMB_HEADS) + hg)


# ---------------------------------------------------------------- combine

COMB_HEADS = WAVES  # heads a combine unit: a wave each
COMB_HALVES = 2 if GFX942 else 1  # dims halves a (token, head group) is split into


def fuse_loads(c, t):
    """`fuse_finish`'s loads (rope table row, sinks), issued with the unit's
    first loads."""
    lane, wave, d = c["lane"], c["wave"], c["d"]
    a = c["args"]
    g, r16 = lane // 16, lane % 16
    pos = ld_i32(a["pos"], 2 * t)
    rope_wave = wave == WAVES - 1
    cos_sin = rsrc(a["cos_sin"])

    def table(at):
        # the 8 pairs of this lane's dims
        v = [
            fx.Vector(bo.buffer_load(cos_sin, at + 4 * h, vec_width=4, dtype=T.f32))
            for h in range_constexpr(2)
        ]
        return [v[e // 4][e % 4] for e in range(8)]

    # (1, 0) outside the rope wave
    cs = [rope_wave.select(x, fx.Float32(1.0)) for x in table(pos * ROPE + 8 * g)]
    sn = [
        rope_wave.select(x, fx.Float32(0.0)) for x in table(pos * ROPE + HALF + 8 * g)
    ]
    sinks = [
        ld_f32(a["sink"], fx.min(ht * HEAD_TILE + r16, d.heads - 1)) * fx.Float32(LOG2E)
        for ht in range_constexpr(d.head_tiles)
    ]
    return cs, sn, sinks


@traced
def fuse_finish(c, t, accs, nkt, loaded):
    """`stage_combine` of the unit's one live chunk from registers: bf16 PV
    partial (as its store rounds), sink, inverse RoPE, MXFP8 -> XO, published."""
    lane, wave, d, s = c["lane"], c["wave"], c["d"], c["S"]
    st = c["sl"]["st"]
    lst = st + d.heads_pad * nkt
    g, r16 = lane // 16, lane % 16
    cs, sn, sinks = loaded
    for ht in range_constexpr(d.head_tiles):
        hh = ht * HEAD_TILE + r16
        mc = fx.ptr_load(st + (ht * nkt) * HEAD_TILE + r16)
        lc = fx.ptr_load(lst + (ht * nkt) * HEAD_TILE + r16)
        m_final = fx.max(fx.max(fx.Float32(NEG), mc), sinks[ht])
        wgt = hw_exp2(mc - m_final)
        lsum = hw_exp2(sinks[ht] - m_final)
        lsum = lsum + lc * wgt
        inv = fx.Float32(1.0) / lsum
        if const_expr(c["plain_fp8_kv"]):
            # the values' per-tensor scale, as `stage_combine` applies it
            inv = inv * ld_f32(c["args"]["kv_scale"], 0)
        # the combine's sum starts at 0.0: its first term keeps the sign of a zero
        o = [
            bf16_round((fx.Float32(0.0) + bf16_round(accs[ht][dt][i]) * wgt) * inv)
            for i in range_constexpr(4)
            for dt in range_constexpr(4)
        ]
        y = []
        for k in range_constexpr(8):
            e, od = o[2 * k], o[2 * k + 1]
            y += [e * cs[k] + od * sn[k], od * cs[k] - e * sn[k]]
        amax = abs(y[0])
        for v in y[1:]:
            amax = fx.max(amax, abs(v))
        amax = fx.max(amax, xshfl(amax, 16))
        code = mx_code(amax)
        mul = mx_mul(code)
        words = [
            fp8_pack4(*[clamp_fp8(y[4 * q + i] * mul) for i in range(4)])
            for q in range(4)
        ]
        dim0 = hh * HEAD_DIM + 64 * wave + 16 * g

        def store_out(words=words, code=code, dim0=dim0):
            bo.buffer_store(
                fx.Vector.from_elements(words, fx.Int32),
                rsrc(c["xo"]),
                t * (d.q_rows // 4) + dim0 // 4,
                cache_modifier=CM_DEV,
            )
            if g % 2 == 0:
                bo.buffer_store(
                    code,
                    rsrc(c["xos"]),
                    t * (d.q_rows // 32) + dim0 // 32,
                    cache_modifier=CM_DEV,
                )

        if const_expr(d.heads < d.heads_pad):
            # TP8: the padded heads of the tile are not stored
            if hh < d.heads:
                store_out()
        else:
            store_out()
    hg_n = d.heads // COMB_HEADS
    for hg in range_constexpr(hg_n):
        publish(c, c["crdy"], t * hg_n + hg, flag_stride(s * hg_n))


@traced
def stage_combine(c, unit):
    """(token, 8 heads[, 256 dims on gfx942]) `unit`, a wave a head: the
    chunks merged with the sink folded in, bf16, inverse RoPE, MXFP8 of each 32
    -> XO, published (a flag a combine unit)."""
    lane, wave, d, s = c["lane"], c["wave"], c["d"], c["S"]
    a = c["args"]
    hg_n = d.heads // COMB_HEADS
    nu = hg_n * COMB_HALVES  # units a token
    t = unit // nu
    r = unit % nu
    hg = r // COMB_HALVES
    dh = r % COMB_HALVES
    h = hg * COMB_HEADS + wave
    nchunk = c["nchunk"]
    ck = chunk_keys(d, s)
    dims = HEAD_DIM // COMB_HALVES // 64  # 4 on gfx942, 8 on gfx950
    pairs = dims // 2
    # the token's position, the sink and the inverse-RoPE factors do not depend
    # on the key or partial flags: issue them in flight during the krdy wait
    pos = ld_i32(a["pos"], 2 * t)
    sink = ld_f32(a["sink"], h) * fx.Float32(LOG2E)
    d0 = dh * (HEAD_DIM // COMB_HALVES) + lane * dims
    rope_lane = d0 >= NOPE
    jj = fx.max((d0 - NOPE) // 2, 0)
    cs = [
        rope_lane.select(ld_f32(a["cos_sin"], pos * ROPE + jj + i), fx.Float32(1.0))
        for i in range(pairs)
    ]
    sn = [
        rope_lane.select(
            ld_f32(a["cos_sin"], pos * ROPE + HALF + jj + i), fx.Float32(0.0)
        )
        for i in range(pairs)
    ]
    if const_expr("krdy" in c):
        await_flags(c, c["krdy"], 1, lambda u: t)
    kv_len = ld_i32(a["klen"], t, CM_DEV if const_expr("krdy" in c) else 0)
    nlive = (kv_len + ck - 1) // ck
    await_flags(c, c["srdy"], nlive, lambda u: t * nchunk + u)
    # the per-chunk (max, sum) and partial loads are independent: issue them all
    # before the max pass so they stream together
    stvs = [
        fx.Vector(
            bo.buffer_load(
                rsrc(c["pstat"]),
                ((t * nchunk + cc) * d.heads + h) * 2,
                vec_width=2,
                dtype=T.f32,
            )
        )
        for cc in range_constexpr(nchunk)
    ]
    pvs = [
        fx.Vector(
            bo.buffer_load(
                rsrc(c["part"]),
                (((t * nchunk + cc) * d.heads + h) * HEAD_DIM + d0) // 2,
                vec_width=pairs,
                dtype=T.i32,
            )
        )
        for cc in range_constexpr(nchunk)
    ]
    m = fx.Float32(NEG)
    ms, ls, vs = [], [], []
    for cc in range_constexpr(nchunk):
        live = cc < nlive
        stv = stvs[cc]
        pv = pvs[cc]
        mc = fx.Float32(live.select(stv[0], fx.Float32(NEG)))
        ms.append(mc)
        ls.append(fx.Float32(live.select(stv[1], fx.Float32(0.0))))
        vals = []
        for e in range_constexpr(pairs):
            vals += [bf_lo(pv[e]), bf_hi(pv[e])]
        vs.append([fx.Float32(live.select(v, fx.Float32(0.0))) for v in vals])
        m = fmax(m, mc)
    m_final = fmax(m, sink)
    lsum = hw_exp2(sink - m_final)
    tot = [fx.Float32(0.0)] * dims
    for cc in range_constexpr(nchunk):
        # a chunk past the token's kv contributes exactly 0 (its max is NEG so
        # wgt = exp2 underflows, and ls/vs are masked 0): skipping it is
        # bit-identical (the loads above stay one batch)
        if cc < nlive:
            wgt = hw_exp2(ms[cc] - m_final)
            lsum = lsum + ls[cc] * wgt
            tot = [tot[e] + vs[cc][e] * wgt for e in range(dims)]
    inv = fx.Float32(1.0) / lsum
    if const_expr(c["plain_fp8_kv"]):
        # the values' per-tensor scale (`stage_split_plain`)
        inv = inv * ld_f32(a["kv_scale"], 0)
    o = [bf16_round(tot[e] * inv) for e in range(dims)]
    # inverse GPT-J RoPE of each pair: e' = e cos + o sin, o' = o cos - e sin
    y = []
    for i in range_constexpr(pairs):
        e, od = o[2 * i], o[2 * i + 1]
        y += [e * cs[i] + od * sn[i], od * cs[i] - e * sn[i]]
    amax = abs(y[0])
    for v in y[1:]:
        amax = fmax(amax, abs(v))
    if const_expr(COMB_HALVES == 2):
        amax = butterfly(amax, (1, 2, 4), fx.max)  # 32 dims = 8 lanes
        code = mx_code(amax)
        mul = mx_mul(code)
        # cvt_pk_fp8 saturates, so the explicit clamp is redundant
        w0 = fp8_pack4(*[y[i] * mul for i in range(4)])
        bo.buffer_store(
            w0,
            rsrc(c["xo"]),
            t * (d.q_rows // 4) + (h * HEAD_DIM + d0) // 4,
            cache_modifier=CM_DEV,
        )
        if lane % 8 == 0:
            bo.buffer_store(
                code,
                rsrc(c["xos"]),
                t * (d.q_rows // 32) + (h * HEAD_DIM + d0) // 32,
                cache_modifier=CM_DEV,
            )
    else:
        amax = butterfly(amax, (1, 2), fx.max)  # 32 dims = 4 lanes
        code = mx_code(amax)
        mul = mx_mul(code)
        w0 = fp8_pack4(*[clamp_fp8(y[i] * mul) for i in range(4)])
        w1 = fp8_pack4(*[clamp_fp8(y[4 + i] * mul) for i in range(4)])
        bo.buffer_store(
            fx.Vector.from_elements([w0, w1], fx.Int32),
            rsrc(c["xo"]),
            t * (d.q_rows // 4) + (h * HEAD_DIM + d0) // 4,
            cache_modifier=CM_DEV,
        )
        if lane % 4 == 0:
            bo.buffer_store(
                code,
                rsrc(c["xos"]),
                t * (d.q_rows // 32) + (h * HEAD_DIM + d0) // 32,
                cache_modifier=CM_DEV,
            )
    publish(
        c,
        c["crdy"],
        (t * hg_n + hg) * COMB_HALVES + dh,
        flag_stride(s * hg_n * COMB_HALVES),
    )


# ---------------------------------------------------------------- wo_a / wo_b


@traced
def stage_woa(c, task, ops, t0, n, settle=False):
    """Rows 32 task .. of wo_a -> bf16 -> vLLM's MXFP8 of the 32 -> X8B
    (`settle`: the next token tile's rows, in flight, landed first, so this
    tile's LDS stores do not wait behind them)."""
    tid, red, d, lane = c["tid"], c["red"], c["d"], c["lane"]
    split = WOA_SPLIT_K
    gemv_mfmas(c, d.group_k, c["xl"], c["xsl"], red, ops, split, tiled=True, rows=n)
    if const_expr(settle):
        rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    mine = tid < WOA_ROWS * n
    # The rows' quant is the `mine` threads' only: the pack reads lanes
    # lane + 1 .. + 3 of the same 4-lane quad (an unstored lane's gathers may
    # fall past the guard), the butterfly is xor within 32; at a wo_a split's
    # TILE-token task the mine threads are whole waves (192 of 512).
    if mine:
        tl = fx.min(tid // WOA_ROWS, n - 1)
        t = plus(t0, tl)
        row = tid % WOA_ROWS
        tile = row // ROWS
        y = bf16_round(
            row_sum(red, row % ROWS, tl, [tile * split + w for w in range(split)])
        )
        amax = butterfly(abs(y), (1, 2, 4, 8, 16), fx.max)
        code = mx_code(amax)
        q = y * mx_mul(code)
        w = fp8_pack4(
            q,
            *[
                lane_gather(q.bitcast(fx.Int32), fx.min(lane + k, 63)).bitcast(
                    fx.Float32
                )
                for k in (1, 2, 3)
            ],
        )
        if row % 4 == 0:
            bo.buffer_store(
                w,
                rsrc(c["x8b"]),
                t * (d.o_rows // 4) + (task * WOA_ROWS + row) // 4,
                cache_modifier=CM_DEV,
            )
        if row == 0:
            bo.buffer_store(
                code,
                rsrc(c["x8bs"]),
                t * (d.o_rows // 32) + task,
                cache_modifier=CM_DEV,
            )
    gpu.barrier()


def wob_loads(c, task, pred=None):
    a = c["args"]
    return gemv_loads(
        c,
        a["wob"],
        a["wob_s"],
        c["d"].o_rows,
        task * ROWS,
        pred=pred,
        cm=CM_NT if GFX942 else None,
    )


def _wob_store(a, t, col, v0, v1):
    word = bf16_pair(v0, v1).bitcast(fx.Int32)
    bo.buffer_store(word, rsrc(a["out"]), (t * a["out_stride"] + col) // 2)


@traced
def stage_wob(c, task, ops, task2, ops2, has2, t0, n, mark=False, settle=False):
    """Rows 16 task .. (and 16 task2 .., `has2`) of wo_b -> bf16 -> out, or
    (`c["wob_out"]`, the mono layer) the caller's hook with each bf16 pair,
    one task's accumulators (`red`) at a time (a tile's activations stay in
    LDS through them; `settle`: as `stage_woa`'s)."""
    tid, red = c["tid"], c["red"]
    o_rows = c["d"].o_rows
    a = c["args"]
    per = ROWS * n // 2  # bf16 pairs a task
    emit = c.get("wob_out") or (lambda t, col, v0, v1: _wob_store(a, t, col, v0, v1))
    if const_expr(GFX942):
        rp = tid % (ROWS // 2)
        tl = fx.min(tid // (ROWS // 2), n - 1)
        t = plus(t0, tl)

        def one(k):
            # A CTA without a second wo_b task (`has2` false) skips its GEMV and
            # barriers: the task's weights were loaded masked (zeros) and its store
            # was masked, so only work is dropped. `has2` is uniform a CTA.
            gemv_mfmas(
                c, o_rows, c["xl"], c["xsl"], red, ops if k == 0 else ops2, rows=n
            )
            if const_expr(settle):
                rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()
            if const_expr(mark and k == 0):
                stamp(c, 15)
            if tid < per:
                col = (task if k == 0 else task2) * ROWS + 2 * rp
                v0 = row_sum(red, 2 * rp, tl)
                v1 = row_sum(red, 2 * rp + 1, tl)
                emit(t, col, v0, v1)
            gpu.barrier()

        one(0)
        if has2:
            one(1)
    else:
        gemv_mfmas(c, o_rows, c["xl"], c["xsl"], red, ops, rows=n)
        gemv_mfmas(c, o_rows, c["xl"], c["xsl"], red + RED, ops2, rows=n)
        if const_expr(settle):
            rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if const_expr(mark):
            stamp(c, 15)
        k = tid // per
        if (tid < 2 * per) & ((k == 0) | has2):
            u = tid % per
            rp = u % (ROWS // 2)
            tl = u // (ROWS // 2)
            t = plus(t0, tl)
            rk = red + k * RED
            col = (k == 0).select(task, task2) * ROWS + 2 * rp
            v0 = row_sum(rk, 2 * rp, tl)
            v1 = row_sum(rk, 2 * rp + 1, tl)
            emit(t, col, v0, v1)
        gpu.barrier()


# ---------------------------------------------------------------- kernel


def back_plan(key):
    """(nchunk, n_split, n_comb, COMB0, WOA0, WOB0, early_wob) of a build."""
    s, d = key.tokens, Dims(key.tp)
    ck = chunk_keys(d, s)
    nchunk = cdiv(KEYS, ck)
    n_split = s * nchunk
    n_comb = s * (d.heads // COMB_HEADS) * COMB_HALVES
    COMB0 = n_split % BLOCKS
    assert d.woa_tasks <= BLOCKS
    assert BLOCKS < d.wob_tasks <= 2 * BLOCKS
    # the GEMVs past the attention units, so CTAs without attention work have
    # their weights in flight from the start
    WOA0 = (n_split + n_comb) % BLOCKS
    # half a grid past wo_a's units on gfx942, so wo_b's extra-task CTAs are
    # disjoint from the wo_a split
    WOB0 = (WOA0 + d.woa_tasks + (BLOCKS // 2 if GFX942 else 0)) % BLOCKS
    # wo_b's weights before the wo_a stage only while the wo_a CTAs have no
    # attention work (loads complete in issue order: else they would hold up
    # wo_a's activation rows)
    early_wob = n_split + n_comb + d.woa_tasks <= BLOCKS
    return nchunk, n_split, n_comb, COMB0, WOA0, WOB0, early_wob


def back_lds_members(s: int, d: Dims) -> dict:
    """K2's attention LDS structs: the split stage's and the GEMVs' (a union's
    members: one at a time)."""
    rows = tile_rows(s)
    ck = chunk_keys(d, s)

    @fx.struct
    class SplitLds:
        q: fx.Array[fx.Int32, d.heads_pad * Q_ROW, 16]
        raw: fx.Array[fx.Int32, ck * REC // 4, 16]
        p: fx.Array[fx.Int32, d.heads_pad * p_row(d, s), 16]
        st: fx.Array[fx.Float32, 2 * d.heads_pad * (WAVES // head_groups(d, s)), 16]

    @fx.struct
    class GemvLds:
        red: fx.Array[fx.Float32, RED if GFX942 else 2 * RED, 16]
        xl: fx.Array[fx.Int32, rows * lds_row(d.group_k // 4), 16]
        xsl: fx.Array[fx.Int32, rows * lds_row(d.group_k // 32), 16]

    return {"split": SplitLds, "gemv": GemvLds}


def back_context(key, lds, args: dict, scratch, tag, layout=None) -> dict:
    """The attention back's context: LDS views (`lds`: an allocated
    `back_lds`, or a dict of the members' views), mailbox (tag `tag`),
    scratch regions, arguments by name."""
    s, d = key.tokens, Dims(key.tp)
    tid = fx.thread_idx.x
    if isinstance(lds, dict):
        spl, gml = lds["split"], lds["gemv"]
    else:
        spl, gml = lds.split.peek(), lds.gemv.peek()
    c = {
        "S": s,
        "tid": tid,
        "bid": fx.block_idx.x,
        "lane": tid % 64,
        "wave": tid // 64,
        "red": gml.red.ptr,
        "xl": gml.xl.ptr,
        "xsl": gml.xsl.ptr,
        "d": d,
        "ratio": key.ratio,
        "tuned": key.tuned,
        "plain_fp8_kv": key.plain_fp8_kv,
        "fuse": key.fuse,
        "fast": key.fast,
        "mb": Mailbox(tag),
        "nchunk": back_plan(key)[0],
        "sl": {"q": spl.q.ptr, "raw": spl.raw.ptr, "p": spl.p.ptr, "st": spl.st.ptr},
        "args": args,
    }
    for region, (off, _) in (
        layout or back_scratch(s, d, start=front_end(s, d))
    ).items():
        c[region] = scratch + fx.Int64(off)
    return c


EPOCH_MARKS = 4  # word offset of the per-CTA marks in the epoch buffer


@traced
def epoch_begin(c, epoch, ep):
    """This CTA has read the launch pair's epoch: its own mark word (no
    contended atomic) := ep + 1, which `epoch_end` checks."""
    if c["tid"] == 0:
        bo.buffer_store(
            ep + 1, rsrc(epoch), EPOCH_MARKS + c["bid"], cache_modifier=CM_DEV
        )


@traced
def epoch_end(c, epoch, ep, reset=None):
    """CTA 0, once every CTA marked this epoch (thread u checks CTA u's mark):
    `reset()` (state later pairs must find cleared), then the epoch moved on.
    The next pair's hand-offs carry a tag no earlier pair wrote; later launches'
    kernels start after this one ends."""
    if c["bid"] == 0:
        tid = c["tid"]
        if tid < BLOCKS:
            r = rsrc(epoch)

            def load_mark():
                return fx.Int32(
                    bo.buffer_load(
                        r,
                        EPOCH_MARKS + tid,
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )

            _ = spin_until(load_mark, lambda v: v != ep + 1)
        gpu.barrier()
        if tid == 0:
            if const_expr(reset is not None):
                reset()
            gstore(epoch, ep + 1, words=1)


# the split stage's 240 units start this many bids in, so the CTAs a couple of
# stages later carry are not the ones with the split's record loads
SPLIT0 = 16


@traced
def run_back(c, key, bid, pre=None, rows=None):
    """The attention back's stages on this CTA: split, combine, wo_a, wo_b."""
    s = key.tokens
    dd = Dims(key.tp)
    # plain ints: a Python object read inside traced control flow is carried
    woa_tasks, groups, heads, group_k = dd.woa_tasks, dd.groups, dd.heads, dd.group_k
    q_rows, o_rows, wob_tasks = dd.q_rows, dd.o_rows, dd.wob_tasks
    a = c["args"]
    tiles = token_tiles(s)
    _, n_split, n_comb, COMB0, WOA0, WOB0, early_wob = back_plan(key)
    stamp(c, 0)
    split0 = SPLIT0 if key.fast else 0
    one = n_split <= BLOCKS and not key.fast  # a unit a CTA at most
    for unit in range(first_task(bid, split0), n_split, BLOCKS):
        if const_expr(c["plain_fp8_kv"]):
            stage_split_plain(c, unit, pre if one else None, rows if one else None)
        else:
            stage_split(c, unit, pre if one else None)
    stamp(c, 1)
    if const_expr(not c["fuse"]):
        for unit in range(first_task(bid, COMB0), n_comb, BLOCKS):
            stage_combine(c, unit)
    gpu.barrier()
    stamp(c, 2)
    # the GEMV weights, every CTA right after its attention work: its wo_a
    # task (if any), then its one or two wo_b tasks
    # gfx942 fast builds: one wo_a unit a (row task, token tile), so twice
    # the CTAs do the stage (the 32-row MX group stays whole a unit)
    woa_split = key.fast and len(tiles) > 1 and woa_tasks * len(tiles) <= BLOCKS
    woa_units = woa_tasks * (len(tiles) if woa_split else 1)
    woa_unit = first_task(bid, WOA0)
    has_woa = woa_unit < woa_units
    wu = fx.min(woa_unit, woa_units - 1)
    if const_expr(woa_split):  # noqa: SIM108
        woa_t = wu % woa_tasks
    else:
        woa_t = fx.min(woa_unit, woa_tasks - 1)
    ops = gemv_loads(
        c,
        a["woa"],
        a["woa_s"],
        group_k,
        woa_t * WOA_ROWS,
        WOA_SPLIT_K,
        tiled=True,
        pred=has_woa,
    )
    wob_task = first_task(bid, WOB0)
    if const_expr(GFX942):
        # Split the tasks past BLOCKS tile-wise over CTAs without a second task
        # so the stage's critical path drops from 4 to 3 passes.
        help_n = wob_tasks - BLOCKS
        help_split = len(tiles) > 1 and 3 * help_n <= BLOCKS
        hsel = fx.max(wob_task - help_n, 0)
        if const_expr(help_split):
            help_on = (wob_task >= help_n) & (wob_task < help_n + 2 * help_n)
            help_tile = hsel % 2
            help_task = fx.min(BLOCKS + hsel // 2, wob_tasks - 1)
        else:
            help_on = (wob_task >= help_n) & (wob_task < 2 * help_n)
            help_tile = fx.Int32(0)
            help_task = fx.min(BLOCKS + hsel, wob_tasks - 1)
    else:
        help_split = False
        wob_second = wob_task + BLOCKS
        help_on = wob_second < wob_tasks
        help_tile = fx.Int32(0)
        help_task = fx.min(wob_second, wob_tasks - 1)

    def wob_weights():
        return (
            wob_loads(c, wob_task),
            wob_loads(c, help_task, pred=help_on),
        )

    if const_expr(early_wob):
        ops1, ops2 = wob_weights()
    if const_expr(c.get("tl") is not None):
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
    stamp(c, 8)
    # wo_a: every token tile of its group's XO rows, the next tile's in flight;
    # tuned at some widths (``plan.ardy_tiles``) a tile once its own tokens' XO
    # is in, its flags published at its end, wo_b taking it once every task did
    ntiles = ardy_tiles(s, c["tuned"], key.tp)
    per_tile = ntiles > 1
    # TP4: wo_a waits on every token's combine flags up front, so the next tile's
    # XO rows are in flight under this tile's GEMV (wo_b still takes tile 0 early)
    woa_all = per_tile and key.tp == 4
    settle_next = c["tuned"] or c.get("fast", False)  # the next tile's rows land first
    hpc = heads // COMB_HEADS * COMB_HALVES  # combine units a token
    ccopy = fast_copy(c, bid, flag_stride(s * hpc))
    acopy = fast_copy(c, bid, woa_units if woa_split else woa_tasks * ntiles)
    if has_woa:
        grp = woa_t // (woa_tasks // groups)
        xo = (
            c["xo"],
            c["xos"],
            q_rows // 4,
            grp * group_k // 4,
            group_k // 4,
            q_rows // 32,
            grp * group_k // 32,
            group_k // 32,
        )
        if const_expr(woa_split):
            # this unit's token tile only (last tile may be shorter than TILE)
            def _woa_tile(t0_, n_):
                await_flags(
                    c,
                    c["crdy"],
                    n_ * COMB_HALVES,
                    lambda u: on_copy(
                        ccopy,
                        (t0_ + u // COMB_HALVES) * hpc
                        + grp * COMB_HALVES
                        + u % COMB_HALVES,
                    ),
                    sleep=8,
                )
                stamp(c, 9)
                regs = rows_loads(c, *xo, t0_, n_)
                rows_store(c, regs, group_k // 4, group_k // 32, c["xl"], c["xsl"], n_)
                stage_woa(c, woa_t, ops, t0_, n_)
                publish(c, c["ardy"], wu, woa_units)
                stamp(c, 10)

            ti_w = wu // woa_tasks
            if const_expr(s % TILE == 0):
                _woa_tile(plus(0, ti_w * TILE), TILE)
            else:
                if ti_w < len(tiles) - 1:
                    _woa_tile(plus(0, ti_w * TILE), TILE)
                else:
                    _woa_tile(tiles[-1][0], tiles[-1][1])
        else:
            n0 = tiles[0][1] if per_tile and not woa_all else s
            await_flags(
                c,
                c["crdy"],
                n0 * COMB_HALVES,
                lambda u: on_copy(
                    ccopy,
                    (u // COMB_HALVES) * hpc + grp * COMB_HALVES + u % COMB_HALVES,
                ),
            )
            stamp(c, 9)
            regs = rows_loads(c, *xo, *tiles[0])
            for ti in range_constexpr(len(tiles)):
                t0, n = tiles[ti]
                if const_expr(per_tile and not woa_all and ti > 0):
                    await_flags(
                        c,
                        c["crdy"],
                        n * COMB_HALVES,
                        lambda u, t0=t0: on_copy(
                            ccopy,
                            (t0 + u // COMB_HALVES) * hpc
                            + grp * COMB_HALVES
                            + u % COMB_HALVES,
                        ),
                        sleep=8,
                    )
                    regs = rows_loads(c, *xo, t0, n)
                rows_store(c, regs, group_k // 4, group_k // 32, c["xl"], c["xsl"], n)
                ahead = ti + 1 < len(tiles) and (not per_tile or woa_all)
                if const_expr(ahead):
                    regs = rows_loads(c, *xo, *tiles[ti + 1])
                stage_woa(c, woa_t, ops, t0, n, settle=settle_next and ahead)
                if const_expr(per_tile):
                    publish(c, c["ardy"], ti * woa_tasks + woa_t, woa_tasks * ntiles)
            stamp(c, 10)
            if const_expr(not per_tile):
                publish(c, c["ardy"], woa_t, woa_tasks)
    stamp(c, 3)
    # wo_b
    if const_expr(not early_wob):
        ops1, ops2 = wob_weights()
    stamp(c, 11)
    # the wo_b CTAs' longest wait: a longer backoff keeps their spins off the
    # wo_a weight stream (the fillers that pay at this stage keep waiters quiet)
    await_flags(c, c["ardy"], woa_units, lambda u: on_copy(acopy, u), sleep=8)
    stamp(c, 12)
    x8b = (
        c["x8b"],
        c["x8bs"],
        o_rows // 4,
        0,
        o_rows // 4,
        o_rows // 32,
        0,
        o_rows // 32,
    )
    regs = rows_loads(c, *x8b, *tiles[0])
    for ti in range_constexpr(len(tiles)):
        t0, n = tiles[ti]
        if const_expr(per_tile and ti > 0):
            await_flags(
                c,
                c["ardy"],
                woa_tasks,
                lambda u, ti=ti: on_copy(acopy, ti * woa_tasks + u),
                sleep=8,
            )
            regs = rows_loads(c, *x8b, t0, n)
        rows_store(c, regs, o_rows // 4, o_rows // 32, c["xl"], c["xsl"], n)
        if const_expr(ti == 0):
            stamp(c, 14)
        ahead = ti + 1 < len(tiles) and not per_tile
        if const_expr(ahead):
            regs = rows_loads(c, *x8b, *tiles[ti + 1])
        stage_wob(
            c,
            wob_task,
            ops1,
            help_task,
            ops2,
            help_on & (help_tile == (ti % 2 if help_split else 0))
            if GFX942
            else help_on,
            t0,
            n,
            mark=ti == 0,
            settle=settle_next and ahead,
        )
        if const_expr(ti == 0):
            stamp(c, 13)
    stamp(c, 4)

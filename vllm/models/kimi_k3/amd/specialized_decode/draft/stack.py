# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One TP8 launch for all five DSpark GQA decoder layers at seven rows.

The first iteration prepares layer zero's Q and KV. Each following
iteration consumes them in a 2048-key sliding window, executes the dense
tail and starts the next head. The last iteration ends with RMSNorm.
The two all-reduces per layer reuse the single-layer peer regions and
sentinel protocol, with one contiguous packet per 16-column task.
Separate tagged scratch regions permit CTAs to overlap adjacent layers.
All 256 workgroups must be resident, as for the target decoder.
"""

import hashlib
import os
from pathlib import Path

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import Int32, Int64, T

from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk
from vllm.models.kimi_k3.amd.specialized_decode.draft.kernel import (
    HEAD_DIM,
    HIDDEN,
    KSPLIT,
    KV_HEADS,
    LDS_PAD,
    LOG2E,
    MAX_S,
    NHEAD,
    NR,
    NW,
    OK,
    PAIRS,
    Q_HEADS,
    QK_K,
    ROWS,
    TL_POINTS,
    TP,
    DraftPostBuild,
    check,
    finish_head_rows,
    gu_split,
    gu_tasks,
    norm_parts,
    peer_half_bytes,
    peer_layout,
    rows_store,
    store_act,
    wait_flags,
    wait_rstd,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.abi import FAILED, RECORD_WORDS
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import (
    TAG_SLOTS,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.debug import (
    region_ids,
    stamp,
    stamp_begin,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    CM_DEV,
    CM_NT,
    CM_SYS,
    ballot,
    bf2_f32,
    bf16_pair,
    bf16_round,
    butterfly,
    hw_exp2,
    lane_gather,
    ld_i32,
    lds_bytes,
    load_ptr64,
    memrealtime,
    readlane,
    row_sum,
    rsrc,
    traced,
    uniform,
    unlikely,
    xshfl,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import (
    BLOCKS,
    LDS_BYTES,
    THREADS,
    WAVES,
    k2sync,
    key_tuple,
    pair_layout,
    source_digest,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ranks import peer_bases
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.sync import (
    CHECK_POLLS,
    SENT,
    WAIT_TICKS,
    Mailbox,
    _noted,
    _spin,
    _tag_tree,
    ld_health,
    preg,
    publish,
    sent_word,
    shift,
    sreg,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.run import lane_iota
from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import gemv
from vllm.models.kimi_k3.amd.specialized_decode.runtime.tiled import pack
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled
from vllm.v1.attention.ops.flydsl_kernels.mma_utils import mma

REGIONS = dk.REGIONS + ("srdy", "ardy")
_SOURCES = hashlib.sha256(
    Path(__file__).read_bytes()
    + dk._SOURCES.encode()
    + source_digest("run.py").encode()
).hexdigest()[:16]
_STREAM = fx.Stream(None)

# SWA decode for one seven-row request. Each of 66 CTAs owns a KV
# head / 64-key split. Three independent waves score 16 query columns
# each. Rows, tiles and MFMA order follow flydsl_swa_gqa.
SW_NS = 33
SW_NP = 48
SW_K = KV_HEADS * SW_NS
SW_N = Q_HEADS * 8
GU_EARLY_STEPS = 6
# The last 32 workgroups reduce the down projection. Keep the K/V
# producers and all sixteen finishers off those workgroups.
QKV_FINISH = 208
QKV_XOR = 128


def sw_vec(addr, off):
    return fx.Vector(
        bo.buffer_load(rsrc(addr), off, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV)
    )


@traced
def sw_gather(c, a, sl, nq, t0, kvh, q0=None):
    # Waves 0..3 load K and 4..7 load V. The table stores element strides.
    # The K lanes are already in MFMA order. Widen once for all 3 Q tiles.
    lane, wave, tid = c["lane"], c["wave"], c["tid"]
    qv = fx.Vector.filled(8, 0, fx.Int32)
    j = wave % 4
    is_k = wave < 4
    tb = fx.min(t0 + j, (sl - 1) >> 4) * 16
    bs = a["cache_bs"]
    lb = tb // bs
    slot = tb - lb * bs
    page = uniform(ld_i32(a["bt"], lb))
    base = fx.Int64(fx.Uint32(page)) * fx.Int64(a["cache_s0"])
    base = base + fx.Int64(kvh * a["cache_s1"])
    # The page can be more than four GiB from the start of the pool.
    base = a["cache"] + base * fx.Int64(2)
    tok = is_k.select(lane % 16, lane // 4)
    dim = is_k.select(lane // 16, (lane % 4) + 4)
    elem = (slot + tok) * a["cache_s2"] + dim * 16
    # Slots touched by this draft block may span two 64-key splits.
    # All CTA waves choose the same branch, including the clamped tail.
    if const_expr(not c["swa_pair"]):  # noqa: SIM102 - compile-time guard
        if (t0 + 4) * 16 > sl - nq:
            if tid < 2:
                c["poll"]([(a["pending"], 12 + kvh + 2 * tid, 1)])
            gpu.barrier()
    # Two aligned vectors supply the 16 BF16 coordinates.
    lo = sw_vec(base, elem // 2)
    hi = sw_vec(base, elem // 2 + 4)
    if const_expr(c["swa_pair"]):  # noqa: SIM102 - compile-time guard
        if (t0 + 4) * 16 > sl - nq:
            # This step's rows: (word, tag) pairs of the finisher's cache words
            # plus the slot it wrote. A row whose slot is not this position's
            # physical slot waits for the drained head flag and rereads.
            p = tb + tok
            new = (p >= sl - nq) & (p < sl)
            r = fx.min(fx.max(p - (sl - nq), 0), nq - 1) + q0
            r = fx.min(fx.max(r, 0), 6)
            isv = (~is_k).select(fx.Int32(1), fx.Int32(0))
            row = ((kvh * 2 + isv) * 7 + r) * 34
            pairs = (dim - isv * 4) * 8
            vals = _poll_tagged(
                c, a["kvmb"], (row + pairs) * 2, 4, new, [(row + 32) * 2]
            )
            sv = vals[8:]
            phys = page * bs + slot + tok
            use = new & (sv[0] == phys)
            lo = fx.Vector.from_elements(
                [use.select(vals[e], lo[e]) for e in range(4)], fx.Int32
            )
            hi = fx.Vector.from_elements(
                [use.select(vals[4 + e], hi[e]) for e in range(4)], fx.Int32
            )
            if new & (sv[0] != phys):
                c["poll"]([(a["pending"], 12 + kvh + 2 * isv, 1)])
                lo = sw_vec(base, elem // 2)
                hi = sw_vec(base, elem // 2 + 4)
            if wave < 3:
                qcol, qg = lane % 16, lane // 16
                qn = wave * 16 + qcol
                qrow = qn // 6
                qhh = qn - qrow * 6
                qrow_c = (qrow < nq).select(qrow, 0)
                qp = ((q0 + qrow_c) * Q_HEADS + kvh * 6 + qhh) * 32 + qg * 8
                qv = fx.Vector.from_elements(
                    _poll_tagged(c, a["qmb"], qp * 2, 4), fx.Int32
                )
    # K: two 64-lane b128 arrays. V: contiguous 32-byte records per lane
    # for read_tr16. Each wave owns exactly 2048 bytes.
    ptr = c["xl"] + wave * 512
    dst = ptr + is_k.select(lane * 4, lane * 8)
    fx.ptr_store(lo.bitcast(fx.Int32), dst)
    fx.ptr_store(hi.bitcast(fx.Int32), dst + is_k.select(fx.Int32(256), fx.Int32(4)))
    if const_expr(not c["swa_pair"]):  # noqa: SIM102 - compile-time guard
        if tid < 6:
            c["poll"]([(a["pending"], kvh * 6 + tid, 1)])
    gpu.barrier()
    return qv


@traced
def sw_tile(c, a, q0, nq, sl, t0, kvh, sp, qv=None):
    lane, wave = c["lane"], c["wave"]
    col, g = lane % 16, lane // 16
    n = wave * 16 + col
    row = n // 6
    hh = n - row * 6
    row_c = (row < nq).select(row, 0)
    if const_expr(c["swa_pair"]):
        qa = fx.Vector.from_elements([qv[e] for e in range(4)], fx.Int32)
        qb = fx.Vector.from_elements([qv[4 + e] for e in range(4)], fx.Int32)
        if (t0 + 4) * 16 <= sl - nq:
            qp = ((q0 + row_c) * Q_HEADS + kvh * 6 + hh) * 32 + g * 8
            qw = _poll_tagged(c, a["qmb"], qp * 2, 4)
            qa = fx.Vector.from_elements(qw[:4], fx.Int32)
            qb = fx.Vector.from_elements(qw[4:], fx.Int32)
        qa = qa.bitcast(fx.BFloat16)
        qb = qb.bitcast(fx.BFloat16)
    else:
        qo = ((q0 + row_c) * OK + (kvh * 6 + hh) * 64 + g * 16) // 2
        qa = sw_vec(a["query"], qo).bitcast(fx.BFloat16)
        qb = sw_vec(a["query"], qo + 4).bitcast(fx.BFloat16)
    sc = fx.Float32(0.125 * LOG2E)
    pos = sl - nq + row
    vt, vp = lane // 4, lane % 4
    v_bytes = fx.recast_iter(fx.Uint8, c["xl"] + 2048)
    ks = []
    for i in range_constexpr(4):
        ptr = c["xl"] + i * 512 + lane * 4
        typ = fx.Vector.make_type(4, fx.Int32)
        ka = fx.Vector(fx.ptr_load(ptr, result_type=typ)).bitcast(fx.BFloat16)
        kb = fx.Vector(fx.ptr_load(ptr + 256, result_type=typ)).bitcast(fx.BFloat16)
        ks.append((ka, kb))
    qk = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.BFloat16))
    pv = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 16, fx.BFloat16))
    zero = fx.Vector.filled(4, 0.0, fx.Float32)
    neg = fx.Float32(float("-inf"))
    mx = neg
    scores = []
    for i in range_constexpr(4):
        ka, kb = ks[i]
        score = mma(qk, mma(qk, zero, ka, qa), kb, qb) * sc
        vals = []
        for j in range_constexpr(4):
            tok = (t0 + i) * 16 + g * 4 + j
            vals.append(((tok <= pos) & (tok > pos - 2048)).select(score[j], neg))
        v = fx.Vector.from_elements(vals, fx.Float32)
        mx = fx.max(mx, v.reduce(fx.ReductionOp.MAX))
        scores.append(v)
    mx = fx.max(mx, mx.shuffle_xor(16, 64))
    mx = fx.max(mx, mx.shuffle_xor(32, 64))
    safe = (mx > neg).select(mx, fx.Float32(0.0))
    acc = [zero for _ in range(4)]
    lsum = fx.Float32(0.0)
    for i in range_constexpr(4):
        v_ops = []
        for h in range_constexpr(4):
            p = fx.to_llvm_ptr(v_bytes + (vt * 128 + vp * 8 + i * 2048 + h * 32))
            raw = rocdl.ds_read_tr16_b64(T.vec(4, T.i16), p).result
            v_ops.append(fx.Vector(raw).bitcast(fx.BFloat16))
        probs = [
            (scores[i][j] - safe).exp2(fastmath=arith.FastMathFlags.fast)
            for j in range(4)
        ]
        fp = fx.Vector.from_elements(probs, fx.Float32)
        lsum = lsum + fp.reduce(fx.ReductionOp.ADD)
        prob = fp.to(fx.BFloat16)
        for h in range_constexpr(4):
            acc[h] = mma(pv, acc[h], v_ops[h], prob)
    pair = kvh * SW_NP + n
    for h in range_constexpr(4):
        idx = (pair * SW_NS + sp) * 64 + h * 16 + g * 4
        bo.buffer_store(acc[h], rsrc(a["po"]), idx, cache_modifier=CM_DEV)
    lsum = lsum + lsum.shuffle_xor(16, 64)
    lsum = lsum + lsum.shuffle_xor(32, 64)
    # Wave w exclusively owns n = 16*w .. 16*w + 15, across four
    # groups g. The wave's plain 64-coordinate PO stores must be visible
    # before g=0 publishes either of the two FP32 header words.
    rocdl.sched_barrier(0)
    rocdl.s_waitcnt(vmcnt=0)
    rocdl.sched_barrier(0)
    if g == 0:
        c["mb"].put_words(
            a["pml"],
            (pair * SW_NS + sp) * 2,
            [mx.bitcast(fx.Int32), lsum.bitcast(fx.Int32)],
        )


def _tag_y(c, a, off, y):
    # One lane sends four original dwords. Every even pair address is
    # 16-byte aligned. No consumer reads attn itself on this path.
    c["mb"].put_words(a["y"], off, [y[0], y[1]])
    c["mb"].put_words(a["y"], off + 2, [y[2], y[3]])


@traced
def _spin_nap(load_all, pending, health, alarm, region_id, index, tag, nap):
    """sync._spin with s_sleep(nap) between polls: a waiter that starts long
    before its producers puts less poll traffic on their hot mailbox lines."""
    polls = fx.Int32(0)
    t0 = memrealtime()
    v = load_all()
    why = fx.Int32(0)  # 1: timed out, 2: the rank had failed
    while pending(v) & (why == 0):
        rocdl.s_sleep(nap)
        v = load_all()
        if const_expr(k2sync()):
            polls = uniform(polls + 1)
            if (polls & (CHECK_POLLS - 1)) == 0:
                now = memrealtime()
                t0 = (polls == CHECK_POLLS).select(now, t0)
                failed = ld_health(health, FAILED) != 0
                late = now - t0 > WAIT_TICKS
                why = failed.select(fx.Int32(2), late.select(fx.Int32(1), fx.Int32(0)))
        else:
            failed = ld_health(health, FAILED) != 0
            late = memrealtime() - t0 > WAIT_TICKS
            why = failed.select(fx.Int32(2), late.select(fx.Int32(1), fx.Int32(0)))
    if why == 1:
        bid = fx.block_idx.x
        rec = (bid + 1) * RECORD_WORDS
        if ld_health(health, rec) == 0:
            at = fx.Int32(memrealtime() & 0x7FFFFFFF)
            record = [1, region_id, index, tag, v[1], bid, at, 0]
            for h in range_constexpr(2):
                bo.buffer_store(
                    fx.Vector.from_elements(
                        [fx.Int32(w) for w in record[4 * h : 4 * h + 4]], fx.Int32
                    ),
                    rsrc(health),
                    rec + 4 * h,
                    cache_modifier=CM_SYS,
                )
        bo.buffer_store(fx.Int32(1), rsrc(alarm), 0, cache_modifier=CM_SYS)
        rocdl.s_waitcnt(vmcnt=0)
        bo.buffer_store(fx.Int32(1), rsrc(health), FAILED, cache_modifier=CM_SYS)
    return v


def _poll_nap(c, specs, nap):
    """Mailbox.poll of one device-scope batch, waiting with _spin_nap."""
    mb = c["mb"]
    bases = [_noted(a, "poll") for a, _, _ in specs]
    tag = mb.tag

    def load_all():
        words = []
        for b, (_, i, n) in zip(bases, specs):
            w = fx.Vector(
                bo.buffer_load(
                    rsrc(b),
                    fx.Int32(i) * 2,
                    vec_width=2 * n,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            words += [w[e] for e in range(2 * n)]
        return fx.Vector.from_elements(words, fx.Int32)

    nw = sum(2 * n for _, _, n in specs)

    def pending(v):
        bad = v[1] != tag
        for e in range_constexpr(3, nw, 2):
            bad = bad | (v[e] != tag)
        return bad

    rid = mb.region_ids.get(specs[0][0].region, -1)
    v = _spin_nap(load_all, pending, mb.health, mb.alarm, rid, specs[0][1], tag, nap)
    outs, e = [], 0
    for _, _, n in specs:
        outs.append([v[e + 2 * q] for q in range(n)])
        e += 2 * n
    return outs


# The Y wait starts with the slot (~6 us early on most workers): poll it gently.
Y_POLL_NAP = 20


def _attention_specs(c, sa):
    # Same two vectors per lane and the same tail clamp as row_loads.
    # Batch reads preserve the aligned per-payload epoch contract.
    words = c["S"] * OK // 8
    return [
        (sa["y"], 4 * fx.min(c["tid"] + THREADS * i, words - 1) + 2 * j, 2)
        for i in range(2)
        for j in range(2)
    ]


def _attention_loads_w47(c, sa):
    """Waves 4..7: all 672 tagged Y vectors, three per thread, one batch."""
    i = c["tid"] - 4 * 64
    words = c["S"] * OK // 8
    specs = []
    for r in range(3):
        e = fx.min(i + 256 * r, words - 1)
        specs += [(sa["y"], 4 * e + 2 * j, 2) for j in range(2)]
    pairs = _poll_nap(c, specs, Y_POLL_NAP)
    return [
        fx.Vector.from_elements(pairs[2 * r] + pairs[2 * r + 1], fx.Int32)
        for r in range(3)
    ]


@traced
def _rows_store_w47(c, vecs):
    i = c["tid"] - 4 * 64
    words = c["S"] * OK // 8
    for r in range_constexpr(3):
        e = fx.min(i + 256 * r, words - 1)
        t = e // (OK // 8)
        kk = e % (OK // 8) * 8
        if i + 256 * r < words:
            fx.ptr_store(vecs[r], c["xl"] + (t * (OK + XPAD_PAIR) + kk) // 2)


def _attention_loads(c, sa):
    pairs = c["poll"](_attention_specs(c, sa))
    return [
        fx.Vector.from_elements(pairs[2 * i] + pairs[2 * i + 1], fx.Int32)
        for i in range(2)
    ]


def _poll_tagged(c, addr, dw, nvec, need=None, extra=()):
    """Values of nvec (value, tag) dwordx4 vectors at dword dw (then one vector
    at each dword offset in extra), all tags current."""
    mb = c["mb"]
    base = _noted(addr, "poll")
    tag = mb.tag
    offs = [dw + 4 * k for k in range(nvec)] + list(extra)
    nvec = len(offs)

    def load_all():
        words = []
        for o in offs:
            v = fx.Vector(
                bo.buffer_load(
                    rsrc(base), o, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV
                )
            )
            words += [v[e] for e in range(4)]
        return fx.Vector.from_elements(words, fx.Int32)

    def pending(v):
        tags = [v[i] for i in range(1, 4 * nvec, 2)]
        lo = _tag_tree(tags, "v_min3_u32")
        hi = _tag_tree(tags, "v_max3_u32")
        bad = (lo != tag) | (hi != tag)
        return bad if need is None else bad & need

    rid = mb.region_ids.get(addr.region, -1)
    v = _spin(load_all, pending, mb.health, mb.alarm, rid, dw, tag)
    return [v[i] for i in range(0, 4 * nvec, 2)]


def sw_fma(a, b, c):
    return fx.Float32(fmath.fma(a, b, c))


@traced
def sw_combine(c, a, attn, q0, nq, nact, task):
    # Each residue sums five splits in a fixed order. Paired waves cover
    # disjoint 32-coordinate halves of one head.
    lane, wave = c["lane"], c["wave"]
    if const_expr(c["swa_pair"]):
        row, head, half = task // 3, task % 3 * 4 + wave // 2, wave % 2
        # Heads 4..7 span two KV groups. Skip the six padded head entries.
        header_idx = (head // 6 * SW_NP + row * 6 + head % 6) * SW_NS
    else:
        row, kvh = task // 2, task % 2
    active_waves = 8 if c["swa_pair"] else 6
    packets = 1 if c["swa_pair"] else 2
    # Acquire both FP32 fields before the barrier and the plain PO reads.
    if const_expr(not c["swa_pair"]):
        header_idx = (kvh * SW_NP + row * 6 + fx.min(wave, 5)) * SW_NS
    elem = header_idx + fx.min(lane, fx.max(nact - 1, 0))
    header_ml = fx.Vector.from_elements(
        c["poll"]([(a["pml"], elem * 2, 2)])[0], fx.Int32
    ).bitcast(fx.Float32)
    gpu.barrier()
    if const_expr(c["swa_pair"]):
        paired_coord = half * 32 + lane % 8 * 4
    if (row < nq) & (nact > 0) & (wave < active_waves):
        idx, ml = header_idx, header_ml
        residue = lane // 8
        if const_expr(c["swa_pair"]):  # noqa: SIM108 - specialize before tracing
            coord = paired_coord
        else:
            coord = (lane % 8) * 8
        po = []
        for j in range_constexpr(5):
            off = (idx + fx.min(residue + 8 * j, nact - 1)) * 64 + coord
            rowops = []
            for b in range_constexpr(packets):
                rowops.append(
                    fx.Vector(
                        bo.buffer_load(
                            rsrc(a["po"]),
                            off + b * 4,
                            vec_width=4,
                            dtype=T.f32,
                            cache_modifier=CM_DEV,
                        )
                    )
                )
            po.append(rowops)
        neg = fx.Float32(float("-inf"))
        m = (lane < nact).select(ml[0], neg)
        denom = (lane < nact).select(ml[1], fx.Float32(0.0))
        mx = butterfly(m, (8, 4, 2, 1, 16, 32), fx.max)
        w = hw_exp2(m - (mx > neg).select(mx, fx.Float32(0.0)))
        z = sw_fma(denom, w, xshfl(denom * w, 8))
        den = readlane(butterfly(z, (4, 2, 1, 16, 32)), 63)
        scale = (den > 0.0).select(fx.Float32(1.0) / den, fx.Float32(0.0))
        ww = [
            lane_gather(w.bitcast(fx.Int32), residue + 8 * j).bitcast(fx.Float32)
            for j in range(5)
        ]
        vals = []
        for b in range_constexpr(packets):
            for h in range_constexpr(4):
                lo = sw_fma(ww[0], po[0][b][h], ww[1] * po[1][b][h])
                hi = sw_fma(ww[2], po[2][b][h], ww[3] * po[3][b][h])
                v = (lo + hi) + ww[4] * po[4][b][h]
                # Fold residues in Triton's order (xor 2,1,4).
                vals.append(butterfly(v, (16, 8, 32)) * scale)
        if lane < 8:
            y = (
                fx.Vector.from_elements(vals, fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)
            )
            if const_expr(c["swa_pair"]):
                off = ((q0 + row) * OK + head * 64 + coord) // 2
            else:
                off = ((q0 + row) * OK + (kvh * 6 + wave) * 64 + coord) // 2
            bo.buffer_store(y, rsrc(attn), off, cache_modifier=CM_DEV)
            if const_expr(c["swa_pair"]):
                c["mb"].put_words(a["y"], off, [y[0], y[1]])
            else:
                _tag_y(c, a, off, y)
    # A padded row of the normal attention buffer retains its old value.
    # Copy it unchanged as a tagged word. Rotate the seven row numbers so
    # every physical row has exactly one writer, even when q0 is nonzero.
    if ((row >= nq) | (nact == 0)) & (wave < active_waves) & (lane < 8):
        pad = (q0 + row) % 7
        if const_expr(c["swa_pair"]):
            old = (pad * OK + head * 64 + paired_coord) // 2
            v = fx.Vector(
                bo.buffer_load(
                    rsrc(attn), old, vec_width=2, dtype=T.i32, cache_modifier=CM_DEV
                )
            )
            c["mb"].put_words(a["y"], old, [v[0], v[1]])
        else:
            old = (pad * OK + (kvh * 6 + wave) * 64 + lane * 8) // 2
            _tag_y(c, a, old, sw_vec(attn, old))


@traced
def swa_front(c, key, attn, a):
    """Launch-local split and combine producers. Workers wait before o_proj."""
    bid = c["bid"]
    # Use the first 14 or 21 reduction CTAs during the SWA merge. This keeps
    # the O workers free to issue their gate weights while Y arrives.
    bid = (bid < SW_K).select(
        bid, (bid >= NW).select(bid - (NW - SW_K), fx.Int32(BLOCKS))
    )
    merge_tasks = 21 if c["swa_pair"] else key.tokens * KV_HEADS
    if bid < SW_K + merge_tasks:
        q0 = uniform(ld_i32(a["qsl"], 0))
        nq = uniform(ld_i32(a["qsl"], 1)) - q0
        sl = uniform(ld_i32(a["sl"], 0))
        lo = fx.max(sl - nq - 2047, 0) >> 4
        count = fx.max((((sl - 1) >> 4) - lo + 4) >> 2, 0)
        nact = ((nq > 0) & (sl > 0)).select(count, 0)
        if bid < SW_K:
            kvh, sp = bid // SW_NS, bid % SW_NS
            if sp < nact:
                qv = sw_gather(c, a, sl, nq, lo + sp * 4, kvh, q0)
                if c["wave"] < 3:
                    sw_tile(c, a, q0, nq, sl, lo + sp * 4, kvh, sp, qv)
                # Later rows_store aliases the split waves' KV tile in xl.
                # No wave may reuse xl until all three have retired.
                gpu.barrier()
            else:
                if c["tid"] < SW_NP:
                    # Every possible header is rewritten in every slot. A short
                    # window between two long replays must invalidate old tags.
                    empty = (kvh * SW_NP + c["tid"]) * SW_NS + sp
                    c["mb"].put_words(a["pml"], empty * 2, [fx.Int32(0), fx.Int32(0)])
        else:
            sw_combine(c, a, attn, q0, nq, nact, bid - SW_K)


def scratch_layout(key: DraftPostBuild) -> dict:
    """The private epoch covers ACT, QKV, SWA headers and attention pairs."""
    s = key.tokens
    lay = pair_layout(
        (
            ("msq1", NR * s),
            ("msq2", NR * s),
            ("gurdy", gu_tasks(key.inter)),
            ("qkvrdy", BLOCKS),
            ("srdy", SW_K),
            ("ardy", SW_N),
        ),
        align=256,
    )
    end = max(o + n for o, n in lay.values())
    for name, nbytes in (
        ("res", s * HIDDEN * 2),
        # Each BF16 pair is written once per slot, including after epoch wrap.
        ("act", s * key.inter * 4),
        # [task][token][row] FP32 + epoch.
        ("qkvp", BLOCKS * ROWS * s * 8),
        ("po", KV_HEADS * SW_NP * SW_NS * HEAD_DIM * 4),
        ("pml", KV_HEADS * SW_NP * SW_NS * 16),
    ):
        end = -(-end // 256) * 256
        lay[name] = (end, nbytes)
        end += nbytes
    lay["y"] = (-(-end // 256) * 256, s * OK * 4)
    end = sum(lay["y"])
    lay["qmb"] = (-(-end // 256) * 256, s * Q_HEADS * 32 * 8)
    end = sum(lay["qmb"])
    lay["kvmb"] = (-(-end // 256) * 256, KV_HEADS * 2 * s * 34 * 8)
    return lay


def scratch_bytes(key: DraftPostBuild) -> int:
    lay = scratch_layout(key)
    return max(o + n for o, n in lay.values())


def native(lane, wave, w, nbytes, row0, k, live, *, start=0, stop=None, dead=False):
    """Read MFMA tiles for steps [start, stop). Reducers issue out-of-bounds loads."""
    per, n = gemv.chunks(k)
    r_w = rsrc(w, nbytes)
    head = live.select(row0 * (k // 2) + lane * 4, fx.Int32(nbytes // 4))
    out = []
    for i in range(start, per if stop is None else stop):
        ch = fx.min(wave + WAVES * i, n - 1)
        base = head + ch * 1024
        if const_expr(dead and per * WAVES != n):
            # A chunk past K only multiplies zeroed rows: read zeros instead.
            base = (wave + WAVES * i < n).select(base, fx.Int32(nbytes // 4))
        out.append(
            [
                fx.Vector(
                    bo.buffer_load(
                        r_w,
                        base + 256 * q,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_NT,
                    )
                )
                for q in range(4)
            ]
        )
    return out


# Lossless NF12 gate/up (runtime/nf12_stack.py). Per 16-row task and 128-column
# chunk three 1 KiB planes (z, lo, hi), one dwordx4 a lane each in
# native() order, then each task's 1 KiB side block, one dwordx4 a lane: lanes 0..47
# escape entries (four BF16 dwords), lanes 48..63 dword 0 = the base byte x 0x01010101
# of row lane - 48 (one base a row: 5-31% of the intermediate channels are dead, every
# gate/up value ~1e-8).
GU_NF12_TASKS = 224
GU_NF12_CHUNK = 768  # dwords
GU_NF12_PAYLOAD = GU_NF12_TASKS * (HIDDEN // 128) * GU_NF12_CHUNK
GU_NF12_BYTES = (GU_NF12_PAYLOAD + GU_NF12_TASKS * 256) * 4


def gu_nf12_side(lane, w, task, live):
    """The task's side block (escape entries and row bases), one dwordx4 a lane."""
    r_w = rsrc(w, GU_NF12_BYTES)
    off = live.select(
        GU_NF12_PAYLOAD + task * 256 + lane * 4, fx.Int32(GU_NF12_BYTES // 4)
    )
    return fx.Vector(bo.buffer_load(r_w, off, vec_width=4, dtype=T.i32))


def gu_nf12_planes(lane, wave, w, task, live, start, stop):
    """Steps [start, stop) of a gate/up task: per step [z, lo, hi]. Reducers read
    out of bounds."""
    per, n = gemv.chunks(HIDDEN)
    assert per * WAVES == n
    r_w = rsrc(w, GU_NF12_BYTES)
    head = live.select(
        task * (n * GU_NF12_CHUNK) + lane * 4, fx.Int32(GU_NF12_BYTES // 4)
    )
    out = []
    for i in range(start, stop):
        base = head + (wave + WAVES * i) * GU_NF12_CHUNK
        out.append(
            [
                fx.Vector(
                    bo.buffer_load(
                        r_w,
                        base + 256 * p,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_NT,
                    )
                )
                for p in range(3)
            ]
        )
    return out


@traced
def gu_nf12_decode(planes, side, lane):
    """gu_nf12_planes' operands -> native()'s BF16 operands, bit-exact (gemv.nf12_frag
    with the lane's row base). A fragment whose z is 0 takes escape entry lo (side lane
    lo) under a wave-uniform, rarely taken branch. Pinned: LLVM cannot sink the decode
    past a wait."""
    db = fx.Int32(
        rocdl.ds_bpermute(
            T.i32, (fx.Int32(48) + lane % 16) * 4, fx.Int32(side[0]).ir_value()
        )
    )
    out = []
    for i in range_constexpr(len(planes)):
        zv, lv, hv = planes[i]
        out.append([gemv.nf12_frag(zv[q], lv[q], hv[q], db) for q in range(4)])
    for i in range_constexpr(len(planes)):
        for q in range_constexpr(4):
            z = planes[i][0][q]
            lo = planes[i][1][q]
            v = out[i][q]
            hit = z == fx.Int32(0)
            if unlikely(ballot(hit) != 0):
                at = (lo & 63) * 4
                e = [
                    fx.Int32(rocdl.ds_bpermute(T.i32, at, fx.Int32(side[d]).ir_value()))
                    for d in range(4)
                ]
                v = fx.Vector.from_elements(
                    [hit.select(e[d], v[d]) for d in range(4)], fx.Int32
                )
            out[i][q] = v
    return gemv.nf12_pin(out)


# A sender has exactly 56 live lanes, one word per lane. A 64-word
# pitch keeps a 224-byte send in two aligned cache lines. Padding remains
# sentinel. This consumes the footprint of eight of the sixteen reserved rows.
AR_PITCH = 64
AR_TASKS = HIDDEN // ROWS
AR_GROUP = AR_TASKS // NR
AR_WIDTH = 2


def ar_word(src, task, pair):
    return (src * AR_TASKS + task) * AR_PITCH + pair


def ar_item(tid):
    # Each half wave takes one task, with 7 tokens of 8 pairs each.
    # Skip row 7 in each task and the last two task slots in the CTA.
    item = tid * AR_WIDTH
    task = item // AR_PITCH
    row = item // 8 % 8
    live = (task < AR_GROUP) & (row < 7)
    return task, row, item % 8, live


def ar_load(mb, a, starts, live, *, paired=False):
    """Poll every source word together with the standard fail-stop timeout."""
    base = _noted(a, "poll")

    def load_all():
        words = []
        for i in starts:
            v = fx.Vector(
                bo.buffer_load(
                    rsrc(base),
                    fx.Int32(i),
                    vec_width=AR_WIDTH,
                    dtype=T.i32,
                    cache_modifier=CM_SYS,
                )
            )
            words.extend([v[j] for j in range(AR_WIDTH)])
        return fx.Vector.from_elements(words, fx.Int32)

    def pending(v):
        if paired:
            assert len(starts) * AR_WIDTH == 16
            # SENT is all ones, the largest unsigned dword.
            assert SENT == -1
            high = _tag_tree([v[j] for j in range(16)], "v_max3_u32")
            return (high == fx.Int32(SENT)) & live
        bad = v[0] == fx.Int32(SENT)
        for i in range(1, len(starts) * AR_WIDTH):
            bad = bad | (v[i] == fx.Int32(SENT))
        return bad & live

    rid = mb.region_ids.get(a.region, -1)
    return _spin(load_all, pending, mb.health, mb.alarm, rid, fx.Int32(starts[0]), SENT)


# The tagged stack always uses this protocol, for both plain and gathered
# signatures. The private workspace is not shared with another stack.
ACT_PAIRS = 7 * 1792 // 2
ACT_CLEARS = ACT_PAIRS // (4 * NR)
assert ACT_PAIRS == 6272 and ACT_CLEARS == 49 and 4 * ACT_CLEARS * NR == ACT_PAIRS


@traced
def _clear_act(c, r):
    # All 32 reducers enter this branch before reducing AR1. The existing
    # row_squares vmcnt(0) + CTA barrier precedes every MSQ1 publication.
    # No producer or consumer can proceed without every contributing MSQ1.
    tid = c["tid"]
    if tid < ACT_CLEARS:
        i = (r * ACT_CLEARS + tid) * 4
        bo.buffer_store(
            fx.Vector.filled(4, SENT, fx.Int32),
            rsrc(c["act"].value),
            i,
            cache_modifier=CM_DEV,
        )


def _act_starts(c, k):
    assert k == 1792 and c["S"] == 7 and THREADS == 512
    return [4 * fx.min(c["tid"] + THREADS * i, ACT_PAIRS // 4 - 1) for i in range(4)]


@traced
def _act_valid_tail(buf, i, tid):
    # Only 32 lanes contribute to the last LDS row. An inactive lane
    # must supply a non-sentinel for the pending check on every retry.
    assert ACT_PAIRS // 4 - 3 * THREADS == 32
    vec = fx.Vector.filled(4, 0, fx.Int32)
    if tid < 32:
        vec = fx.Vector(
            bo.buffer_load(
                buf,
                i,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
    return vec


def _act_loads(c, k):
    addr = c["act"]
    mb = c["mb"]
    buf = rsrc(_noted(addr, "poll"))
    starts = _act_starts(c, k)

    def load_all():
        words = []
        early = starts[:3] if c["swa_pair"] else starts
        for i in early:
            v = fx.Vector(
                bo.buffer_load(
                    buf,
                    i,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            words.extend([v[j] for j in range(4)])
        if c["swa_pair"]:
            tail = _act_valid_tail(buf, starts[3], c["tid"])
            words.extend([tail[j] for j in range(4)])
        return fx.Vector.from_elements(words, fx.Int32)

    def pending(v):
        # No atomicity across dwords is assumed. A nonempty cell cannot
        # change until all consumers finish and the next graph launches.
        return _tag_tree([v[j] for j in range(16)], "v_max3_u32") == fx.Int32(SENT)

    rid = mb.region_ids[addr.region]
    words = _spin(load_all, pending, mb.health, mb.alarm, rid, starts[0], SENT)
    return [
        fx.Vector.from_elements([words[4 * i + j] for j in range(4)], fx.Int32)
        for i in range(4)
    ]


ACT_VECS = ACT_PAIRS // 4
W67_PER = (ACT_VECS + 127) // 128


def _act_poll_w67(c, xpad):
    """All 1568 ACT vectors by waves 6-7 (13 a lane), one batch a poll; every
    poll stores its vectors straight into the LDS rows (the last, all-valid
    poll overwrites any sentinel), so only the max-word flag is loop-carried."""
    addr = c["act"]
    mb = c["mb"]
    buf = rsrc(_noted(addr, "poll"))
    i = c["tid"] - 384
    k = 1792
    starts = [4 * fx.min(i + 128 * r, ACT_VECS - 1) for r in range(W67_PER)]
    dsts = []
    for r in range_constexpr(W67_PER):
        e = fx.min(i + 128 * r, ACT_VECS - 1)
        t = e // (k // 8)
        kk = e % (k // 8) * 8
        dsts.append(c["xl"] + (t * (k + xpad) + kk) // 2)

    def load_all():
        vecs = [
            fx.Vector(
                bo.buffer_load(buf, st, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV)
            )
            for st in starts
        ]
        hi = _tag_tree([v[j] for v in vecs for j in range(4)], "v_max3_u32")
        for r in range_constexpr(W67_PER):
            # Clamped lanes rewrite vector 1567 with its own (identical) value.
            fx.ptr_store(vecs[r], dsts[r])
        return fx.Vector.from_elements([hi, hi], fx.Int32)

    def pending(v):
        return v[0] == fx.Int32(SENT)

    rid = mb.region_ids[addr.region]
    _spin(load_all, pending, mb.health, mb.alarm, rid, starts[0], SENT)


@traced
def row_squares_early(c, r, msq):
    """dk.row_squares, with the sums computed before the store drain."""
    s, tid = c["S"], c["tid"]
    spare = MAX_S * PAIRS - MAX_S
    assert s * PAIRS <= spare
    gpu.barrier()
    if tid < s:
        tot = fx.ptr_load(c["sq"] + tid * PAIRS)
        for p in range_constexpr(1, PAIRS):
            tot = tot + fx.ptr_load(c["sq"] + (tid * PAIRS + p))
        fx.ptr_store(tot, c["sq"] + (spare + tid))
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if tid < s:
        c["put"](msq, r * s + tid, fx.ptr_load(c["sq"] + (spare + tid)))
    gpu.barrier()


@traced
def ar_reduce(c, r, own, res_in, res_cm, res_dst, msq):
    """Consume two adjacent BF16 pairs per live lane, then publish the MSQ."""
    tid = c["tid"]
    task, row, pair, live = ar_item(tid)
    # Inactive lanes read reserved untouched padding. In particular no
    # inactive lane may re-arm a neighbor's live word.
    safe_task = fx.min(task, AR_GROUP - 1)
    t = fx.min(row, 6)
    at = (r * AR_GROUP + safe_task) * AR_PITCH
    offset = at + live.select(row * 8 + pair, fx.Int32(56))
    starts = [src * AR_TASKS * AR_PITCH + offset for src in range(TP)]
    local = safe_task * 8 + pair
    col = r * dk.COLS + local * 2
    loc = (t * HIDDEN + col) // 2
    residual = fx.Vector(
        bo.buffer_load(
            rsrc(res_in), loc, vec_width=AR_WIDTH, dtype=T.i32, cache_modifier=res_cm
        )
    )
    if const_expr(c["swa_pair"]):
        gbase = _noted(own, "poll")
        gstart = c["rank"] * (AR_TASKS * AR_PITCH) + offset

        def gate_load():
            g = fx.Vector(
                bo.buffer_load(
                    rsrc(gbase),
                    gstart,
                    vec_width=AR_WIDTH,
                    dtype=T.i32,
                    cache_modifier=CM_SYS,
                )
            )
            return fx.Vector.from_elements([g[0], g[1]], fx.Int32)

        def gate_pending(v):
            return ((v[0] == fx.Int32(SENT)) | (v[1] == fx.Int32(SENT))) & live

        grid = c["mb"].region_ids.get(own.region, -1)
        _spin(
            gate_load, gate_pending, c["mb"].health, c["mb"].alarm, grid, gstart, SENT
        )
    words = ar_load(c["mb"], own, starts, live, paired=c["swa_pair"])
    if const_expr(not c["swa_pair"]):  # noqa: SIM102 - compile-time guard
        if live:
            empty = fx.Vector.filled(AR_WIDTH, SENT, fx.Int32)
            for src in range_constexpr(TP):
                bo.buffer_store(
                    empty, rsrc(own.value), starts[src], cache_modifier=CM_SYS
                )

    # Preserve rank order, both BF16 rounds, FMA order and the column
    # position of every contribution to the sum of squares.
    out, packed = [], []
    for j in range_constexpr(AR_WIDTH):
        lo, hi = bf2_f32(words[j])
        for src in range_constexpr(1, TP):
            a0, a1 = bf2_f32(words[src * AR_WIDTH + j])
            lo = lo + a0
            hi = hi + a1
        r0, r1 = bf2_f32(residual[j])
        n0 = bf16_round(bf16_round(lo) + r0)
        n1 = bf16_round(bf16_round(hi) + r1)
        if live:
            fx.ptr_store(n0 * n0 + n1 * n1, c["sq"] + (t * PAIRS + local + j))
        packed.append(bf16_pair(n0, n1).bitcast(fx.Int32))
        out.append((live, t, col + 2 * j, n0, n1))
    if live:
        bo.buffer_store(
            fx.Vector.from_elements(packed, fx.Int32),
            rsrc(res_dst),
            loc,
            cache_modifier=CM_DEV,
        )
    if const_expr(c["swa_pair"]):
        row_squares_early(c, r, msq)
        if live:
            empty = fx.Vector.filled(AR_WIDTH, SENT, fx.Int32)
            for src in range_constexpr(TP):
                bo.buffer_store(
                    empty, rsrc(own.value), starts[src], cache_modifier=CM_SYS
                )
    else:
        dk.row_squares(c, r, msq)
    return out


@traced
def store_act_f(c, acc, task, inter, prefetch, nloads):
    """dk.store_act (tagged path) with the prefetch issued after a barrier that
    follows the ACT store."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    if tid < s * 4:
        tt = tid // 4
        j0 = 2 * (tid % 4)
        act = []
        for j in range_constexpr(2):
            g = bf16_round(row_sum(red, j0 + j, tt))
            u = bf16_round(row_sum(red, 8 + j0 + j, tt))
            e2 = hw_exp2(g * fx.Float32(-LOG2E))
            act.append(bf16_round(g / (fx.Float32(1.0) + e2)) * u)
        bo.buffer_store(
            sent_word(bf16_pair(act[0], act[1])),
            rsrc(_noted(c["act"], "put")),
            (tt * inter + 8 * task + j0) // 2,
            cache_modifier=CM_DEV,
        )
    gpu.barrier()
    rocdl.sched_barrier(0)
    ops = prefetch()
    rocdl.sched_barrier(0)
    return ops


@traced
def push_pair(c, acc, task, peers):
    """Send a single BF16 pair per lane, with the usual sentinel encoding."""
    s, tid, red = c["S"], c["tid"], c["red"]
    fx.ptr_store(acc, red + tid * 4)
    gpu.barrier()
    if tid < s * 8:
        tt = tid // 8
        r0 = 2 * (tid % 8)
        v0 = bf16_round(row_sum(red, r0, tt))
        v1 = bf16_round(row_sum(red, r0 + 1, tt))
        word = sent_word(bf16_pair(v0, v1))
        at = ar_word(c["rank"], task, tid)
        for p in range_constexpr(TP):
            bo.buffer_store(word, rsrc(peers[p].value), at, cache_modifier=CM_SYS)
    gpu.barrier()


def o_tile_pair(task, wave, lane):
    """The first two waves send matching pairs on the two O tiles."""
    return task + NW * wave, lane // 8 + wave * 8, 2 * (lane % 8)


@traced
def push_o_tiles(c, acc, second, task, peers):
    """Use vacant token columns 8..14 for the second output tile.

    The two owner waves reduce 56 pairs each, preserving the row_sum
    accumulation order and mailbox locations for both tiles.
    """
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    if lane % 16 < s:
        fx.ptr_store(acc, red + tid * 4)
        fx.ptr_store(second, red + (tid + 8) * 4)
    gpu.barrier()
    if tid < 128:  # noqa: SIM102 - uniform wave branch before the lane mask
        if lane < s * 8:
            tile, tt, r0 = o_tile_pair(task, wave, lane)
            v0 = bf16_round(row_sum(red, r0, tt))
            v1 = bf16_round(row_sum(red, r0 + 1, tt))
            word = sent_word(bf16_pair(v0, v1))
            at = ar_word(c["rank"], tile, lane)
            for p in range_constexpr(TP):
                bo.buffer_store(word, rsrc(peers[p].value), at, cache_modifier=CM_SYS)
    gpu.barrier()


_STACK_BUILDS: dict = {}
XPAD_PAIR = 16  # BF16 pad of the paired build's LDS token rows
STACK_STRIDE = 2 * 1024 * 1024
# Use only the unused end of the initial workspace, below the final
# 2048 bytes reserved for the inter-layer QKV handoff.
EPOCH_BYTES_OFFSET = STACK_STRIDE - 4096
STACK_COLS = (
    "attn",
    "res_in",
    "w_o",
    "w_pn",
    "w_gu",
    "w_d",
    "w_nn",
    "res_out",
    "out",
    "w_qkv",
    "w_qn",
    "w_kn",
    "cos_sin",
    "positions",
    "slots",
    "kv",
    "kv_s0",
    "kv_s1",
    "kv_s2",
    "kv_bs",
    "k_scale",
    "v_scale",
    "q_out",
    "query",
    "cache",
    "cache_s0",
    "cache_s1",
    "cache_s2",
    "cache_bs",
    "ks",
    "vs",
    "bt",
    "sl",
    "qsl",
    "zero",
)
STACK_WORDS = 6 * len(STACK_COLS)
COLUMN = {name: i for i, name in enumerate(STACK_COLS)}


def stack_word(tab, idx):
    lo = uniform(fx.ptr_load(tab + 2 * idx))
    hi = uniform(fx.ptr_load(tab + 2 * idx + 1))
    return (fx.Int64(hi) << 32) | fx.Int64(fx.Uint32(lo))


def gu_lane(tid):
    """The two gate/up packet offsets in BF16 columns, then the live predicate."""
    k = tid * 8
    return k, k + 3584, tid < 448


def qkv_lane(tid):
    """QKV packet offset in its K slice, first token and live predicate."""
    return (tid % 256) * 8, tid // 256, tid % 256 < 224


def norm_word(w, col):
    """Eight contiguous BF16 norm weights. Keep the raw packet until use."""
    return fx.Vector(bo.buffer_load(rsrc(w), col // 2, vec_width=4, dtype=T.i32))


def norm_rows(c, src, cm, k0, kn, k, weight, start, count, stride):
    """Rows in registers use one norm packet and the LDS row pitch of the tile."""
    wv = dk._f8(weight)
    for i in range(count):
        t = start + i * stride
        v = fx.Vector(
            bo.buffer_load(
                rsrc(src),
                (t * HIDDEN + k0 + k) // 2,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=cm,
            )
        )
        rs = fx.ptr_load(c["rstd"] + t)
        xv = dk._f8(v)
        x = dk._w4([xv[j] * rs * wv[j] for j in range(8)])
        xp = XPAD_PAIR if c["swa_pair"] else LDS_PAD
        fx.ptr_store(x, c["xl"] + (t * (kn + xp) + k) // 2)


@traced
def wait_rstd_rows(c, msq, eps, issue):
    """dk.wait_rstd, with ``issue()``'s row loads between the acquire barrier
    and the rstd sums (same values, same order); returns the loaded rows."""
    s, tid = c["S"], c["tid"]
    n = NR * s
    if tid < n:
        v = c["poll"]([(msq, tid, 1)])[0][0]
        fx.ptr_store(v.bitcast(fx.Float32), c["sq"] + tid)
    gpu.barrier()
    rows = issue()
    if tid < s:
        tot = fx.ptr_load(c["sq"] + tid)
        for r in range_constexpr(1, NR):
            tot = tot + fx.ptr_load(c["sq"] + (r * s + tid))
        fx.ptr_store(
            dk.hw_rsq(tot * fx.Float32(1.0 / HIDDEN) + fx.Float32(eps)), c["rstd"] + tid
        )
    gpu.barrier()
    return rows


def _row_vec(src, t, col, cm):
    return fx.Vector(
        bo.buffer_load(
            rsrc(src),
            (t * HIDDEN + col) // 2,
            vec_width=4,
            dtype=T.i32,
            cache_modifier=cm,
        )
    )


@traced
def _norm_store(c, v, t, k, kn, weight):
    """norm_rows' arithmetic and LDS store for one loaded row vector."""
    wv = dk._f8(weight)
    rs = fx.ptr_load(c["rstd"] + t)
    xv = dk._f8(v)
    x = dk._w4([xv[j] * rs * wv[j] for j in range(8)])
    fx.ptr_store(x, c["xl"] + (t * (kn + XPAD_PAIR) + k) // 2)


@traced
def gu_rows_early(c, msq, eps, src, w0, w1):
    """wait_rstd(msq1) + gu_rows with the 14 row loads issued before the sums."""
    k0, k1, live = gu_lane(c["tid"])
    j = fx.min(c["tid"], 447) * 8
    rows = wait_rstd_rows(
        c,
        msq,
        eps,
        lambda: [_row_vec(src, t, kk, 0) for kk in (j, j + 3584) for t in range(7)],
    )
    if live:
        for t in range_constexpr(7):
            _norm_store(c, rows[t], t, k0, HIDDEN, w0)
        for t in range_constexpr(7):
            _norm_store(c, rows[7 + t], t, k1, HIDDEN, w1)
    gpu.barrier()


@traced
def gu_rows(c, src, w0, w1):
    """Seven whole waves each own two 8-column vectors at every row."""
    k0, k1, live = gu_lane(c["tid"])
    if live:
        cm = 0 if c["swa_pair"] else CM_DEV
        norm_rows(c, src, cm, 0, HIDDEN, k0, w0, 0, 7, 1)
        norm_rows(c, src, cm, 0, HIDDEN, k1, w1, 0, 7, 1)
    gpu.barrier()


@traced
def qkv_rows(c, src, w0, k0, cm):
    """Two 224-lane groups own alternating rows of this K slice."""
    tid = c["tid"]
    k, first, live = qkv_lane(tid)
    if live:
        norm_rows(c, src, cm, k0, QK_K, k, w0, first, 3, 2)
        if tid < 224:
            norm_rows(c, src, cm, k0, QK_K, k, w0, 6, 1, 1)
    gpu.barrier()


@traced
def send_qkv(c, acc, task):
    """Every lane writes its current slot, including padded tokens."""
    tid, red = c["tid"], c["red"]
    fx.ptr_store(acc, red + (c["wave"] * 64 + c["lane"]) * 4)
    gpu.barrier()
    if tid < c["S"] * ROWS:
        value = row_sum(red, tid % ROWS, tid // ROWS)
        c["put"](c["qkvp"], task * c["S"] * ROWS + tid, value)


def tiled_loads_dead(lane, wave, w, row0, k):
    """gemv.tiled_loads (all steps) with chunks past K read as zeros."""
    per, n = gemv.chunks(k)
    nbytes = BLOCKS * ROWS * k * 2
    r_w = rsrc(w, nbytes)
    head = row0 * (k // 2) + lane * 4
    out = []
    for i in range(per):
        ch = wave + WAVES * i
        if per * WAVES != n:
            ch = fx.min(ch, n - 1)
        start = head + ch * 1024
        if per * WAVES != n:
            start = (wave + WAVES * i < n).select(start, fx.Int32(nbytes // 4))
        out.append(
            [
                fx.Vector(
                    bo.buffer_load(
                        r_w,
                        start + q * 256,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_NT,
                    )
                )
                for q in range(4)
            ]
        )
    return out


@traced
def stage_native(c, key, a, qpre=None, pre=None):
    """The next layer's head on every CTA: qkv task (row group task / 4, K
    slice bid % 4; its weights in flight over the MSQ2 wait), the slice's
    normed rows (``a["src"]`` x rstd x the next input_layernorm) in LDS, the
    f32 partial -> QKVP; then the finisher CTAs' heads."""
    s, lane, wave, bid = c["S"], c["lane"], c["wave"], c["bid"]
    q = bid % KSPLIT
    task = bid ^ fx.Int32(QKV_XOR)
    if const_expr(qpre is None):
        ops = gemv.tiled_loads(lane, wave, a["w_qkv"], task * ROWS, QK_K)
    else:
        ops = qpre
        if ~pre:
            ops = tiled_loads_dead(lane, wave, a["w_qkv"], task * ROWS, QK_K)
    # Prefetch only immutable weights before MSQ. Inactive lanes read
    # the last complete packet and never access activations or write LDS.
    j = fx.min(c["tid"] % 256, 223) * 8
    nn = norm_word(a["w_nn"], q * QK_K + j)
    rocdl.sched_barrier(0)
    if const_expr(c["swa_pair"]):
        k, first, live = qkv_lane(c["tid"])
        k0 = q * QK_K
        cm = a["src_cm"]
        # Idle lanes read the last complete packet (never used), as the prefetch.
        kc = fx.min(c["tid"] % 256, 223) * 8
        rows = wait_rstd_rows(
            c,
            c["msq2"],
            key.out_eps,
            lambda: [_row_vec(a["src"], first + 2 * i, k0 + kc, cm) for i in range(3)]
            + [_row_vec(a["src"], fx.Int32(6), k0 + kc, cm)],
        )
        if live:
            for i in range_constexpr(3):
                _norm_store(c, rows[i], first + 2 * i, k, QK_K, nn)
            if c["tid"] < 224:
                _norm_store(c, rows[3], fx.Int32(6), k, QK_K, nn)
        gpu.barrier()
    else:
        wait_rstd(c, c["msq2"], key.out_eps)
        stamp(c["tl_on"], c["tls"], c["tid"], 10)
        qkv_rows(c, a["src"], nn, q * QK_K, a["src_cm"])
    xp = XPAD_PAIR if c["swa_pair"] else LDS_PAD
    acc = gemv.mfmas(lane, wave, c["xl"], QK_K + xp, QK_K, s, ops)
    send_qkv(c, acc, task)
    stamp(c["tl_on"], c["tls"], c["tid"], 11)
    if (bid >= QKV_FINISH) & (bid < QKV_FINISH + NHEAD):
        if const_expr(c["swa_pair"]):
            finish_head_rows_pf(c, key, a, bid - QKV_FINISH, wave)
        else:
            finish_head_rows(c, key, a, bid - QKV_FINISH, wave)
    stamp(c["tl_on"], c["tls"], c["tid"], 12)


@traced
def write_head_rows_pf(a, h, t, live, d, is_q, is_v, v, n, cs, sn, slot):
    """dk.write_head_rows (in-stack path) with cos, sin and slot preloaded."""
    p = xshfl(n, 32)
    xc = bf16_round(n * cs)
    ys = bf16_round(p * sn)
    o = is_v.select(
        v, (d < HEAD_DIM // 2).select(bf16_round(xc - ys), bf16_round(xc + ys))
    )
    word = bf16_pair(o, xshfl(o, 1)).bitcast(fx.Int32)
    even = (d % 2) == 0
    if is_q & live & even:
        offset = ((t * Q_HEADS + h) * HEAD_DIM + d) // 2
        bo.buffer_store(word, rsrc(a["q_out"]), offset, cache_modifier=CM_DEV)
        a["mb_next"].put_words(a["qmb_next"], (t * Q_HEADS + h) * 32 + d // 2, [word])
    if ~is_q & live & even:
        kvh2 = (h - Q_HEADS) % KV_HEADS
        isv2 = is_v.select(fx.Int32(1), fx.Int32(0))
        krow = ((kvh2 * 2 + isv2) * 7 + t) * 34
        a["mb_next"].put_words(a["kvmb_next"], krow + d // 2, [word])
        if d == 0:
            a["mb_next"].put_words(a["kvmb_next"], krow + 32, [slot, slot])
    if ~is_q & live & even & (slot >= 0):
        kvh = (h - Q_HEADS) % KV_HEADS
        base = (
            fx.Int64(uniform(slot) // a["kv_bs"]) * fx.Int64(a["kv_s0"])
            + fx.Int64(kvh) * fx.Int64(a["kv_s1"])
            + fx.Int64(uniform(slot) % a["kv_bs"]) * fx.Int64(a["kv_s2"])
        )
        col = d + is_v.select(fx.Int32(HEAD_DIM), fx.Int32(0))
        origin = a["kv"] + base * fx.Int64(2)
        bo.buffer_store(word, rsrc(origin), col // 2, cache_modifier=CM_DEV)


@traced
def finish_head_rows_pf(c, key, a, h, tw):
    """dk.finish_head_rows (tagged) with every independent load issued first."""
    s, lane = c["S"], c["lane"]
    t = fx.min(tw, s - 1)
    live = tw < s
    d = lane
    rg = 4 * h + d // ROWS
    r = d % ROWS
    wq = dk.ld_bf(a["w_qn"], d)
    wk = dk.ld_bf(a["w_kn"], d)
    pos = ld_i32(a["positions"], 2 * t)
    j = d % (HEAD_DIM // 2)
    cs = dk.ld_bf(a["cos_sin"], pos * HEAD_DIM + j)
    sn = dk.ld_bf(a["cos_sin"], pos * HEAD_DIM + HEAD_DIM // 2 + j)
    slot = ld_i32(a["slots"], 2 * t)
    words = c["poll"](
        [(c["qkvp"], ((rg * KSPLIT + i) * s + t) * ROWS + r, 1) for i in range(KSPLIT)],
        batch=KSPLIT,
    )
    v = fx.Float32(0.0)
    for q in range_constexpr(KSPLIT):
        v = v + words[q][0].bitcast(fx.Float32)
    v = bf16_round(v)
    is_q = h < Q_HEADS
    is_v = h >= Q_HEADS + KV_HEADS
    wn = is_q.select(wq, wk)
    ss = dk.wave_sum(v * v)
    rs = dk.hw_rsq(ss * fx.Float32(1.0 / HEAD_DIM) + fx.Float32(key.qk_eps))
    n = bf16_round(bf16_round(v * rs) * wn)
    write_head_rows_pf(a, h, t, live, d, is_q, is_v, v, n, cs, sn, slot)


def build_stack(
    key: DraftPostBuild,
    gather: bool = False,
    advance: bool = False,
    *,
    tagged_qkv: bool = False,
    first: str = "stock",
    mx_ffn: bool = False,
    swa_pair: bool = False,
    nf12: bool = False,
):
    if nf12 and not swa_pair:
        raise ValueError("NF12 gate/up requires the paired BF16 stack")
    if swa_pair and not (
        gather
        and advance
        and tagged_qkv
        and first == "stock"
        and not mx_ffn
        and not key.kv_fp8
        and key.tokens == 7
        and key.inter == 1792
        and key.pre
        and key.post
        and not key.embed
        and not key.timeline
    ):
        raise ValueError("Paired SWA requires the gathered tagged BF16 stack")
    # The stack is built only for ``advance=True, tagged_qkv=True, first="stock",
    # mx_ffn=False``: the private epoch with tagged hand-offs.
    if not (advance and tagged_qkv) or first != "stock" or mx_ffn:
        raise ValueError(
            "The stack requires the tagged QKV hand-offs on the private epoch"
        )
    cache_key = (key, gather, swa_pair, nf12)
    if cache_key in _STACK_BUILDS:
        return _STACK_BUILDS[cache_key]
    check(key)
    assert key.pre and key.post and not key.embed
    assert not gu_split(key.tokens)
    assert not key.timeline and key.tokens == 7 and key.inter == 1792
    assert WAVES == 8 and 2 * NW == AR_TASKS
    assert THREADS == 512 and HIDDEN == 7168 and QK_K == 1792
    assert TP == 8 and ROWS == 16 and AR_TASKS == NR * AR_GROUP == 448
    assert PAIRS == AR_GROUP * 8 and AR_GROUP * AR_PITCH <= THREADS * AR_WIDTH
    assert dk.ar_half_pairs() >= TP * AR_TASKS * AR_PITCH
    size = scratch_bytes(key)
    assert size <= STACK_STRIDE - 2048
    assert (SW_K, SW_NS, SW_NP, KV_HEADS, NR, OK) == (66, 33, 48, 2, 32, 768)
    assert NW + (21 if swa_pair else key.tokens * KV_HEADS) <= BLOCKS
    assert (BLOCKS, KSPLIT, NHEAD, HEAD_DIM, NW) == (256, 4, 16, 64, 224)
    assert QKV_FINISH + NHEAD <= NW and QKV_XOR == BLOCKS // 2
    assert size <= EPOCH_BYTES_OFFSET
    assert dk.LAUNCH_SLOTS % 2 == 0 and BLOCKS * 4 <= 2048
    s, inter = key.tokens, key.inter
    lay = scratch_layout(key)
    # Keep the slot ABI. Only the first half holds active words.
    assert lay["act"][0] % 256 == 0 and lay["act"][1] == ACT_PAIRS * 8
    play = peer_layout()
    half = peer_half_bytes()
    xk = HIDDEN
    # Paired build: token rows padded by 16 BF16 (8 banks a row), else 8.
    xpad = XPAD_PAIR if swa_pair else LDS_PAD
    xwords = max(
        s * (xk + xpad) // 2,
        s * (inter + xpad) // 2,
        s * (OK + xpad) // 2,
        s * (QK_K + xpad) // 2,
    )

    @fx.struct
    class Lds:
        red: fx.Array[fx.Float32, WAVES * 64 * 4, 16]
        sq: fx.Array[fx.Float32, MAX_S * PAIRS, 16]
        rstd: fx.Array[fx.Float32, 16, 16]
        tls: fx.Array[fx.Int64, TL_POINTS, 16]
        xl: fx.Array[fx.Int32, xwords, 16]
        tab: fx.Array[fx.Int32, 2 * STACK_WORDS, 16]

    assert lds_bytes(Lds) <= LDS_BYTES, lds_bytes(Lds)

    keyed = key_tuple(key, _SOURCES) + (("gather", gather),)
    name = "k3_dspark_stack_s7_bf16_pair_o_epoch"
    keyed += (("epoch", True),)
    name += "_embed" if gather else ""
    name += "_qkv_act"
    keyed += (("tagged_qkv", True),)
    if swa_pair:
        name += "_pair"
        keyed += (("swa_pair", True),)
    if nf12:
        name += "_nf12"
        keyed += (("nf12", True),)

    def native_d(*args, **kw):
        return native(*args, dead=swa_pair, **kw)

    gu_early_steps = 5 if swa_pair else GU_EARLY_STEPS

    @traced
    def iteration(env, slot, ocar=None):
        table = env["table"]
        idx = slot * len(STACK_COLS)
        # Load a known zero to rematerialize the lane indices in the loop.
        # Holding their derived values across the backedge spills VGPRs.
        z64 = stack_word(table, idx + len(STACK_COLS) - 1)
        z = fx.Int32(z64)
        tid = (env["w64"] + lane_iota(z)) & (THREADS - 1)
        bid = (env["bid"] + z) & (BLOCKS - 1)
        lane, wave = tid % 64, tid // 64
        peers, rank = env["peers"] + z64, env["rank"] + z
        health, alarm = (
            env["health"] + z64,
            env["alarm"] + z64,
        )
        scratch = env["workspace"] + z64 + fx.Int64(slot) * STACK_STRIDE
        tag = (env["step"] % (1 << 22)) * TAG_SLOTS + slot
        par = slot % 2
        mb = Mailbox(tag, health, alarm, region_ids(REGIONS))
        bases = peer_bases(peers, TP)
        own = load_ptr64(peers, rank)
        peer = {}
        for region in ("ar1", "ar2"):
            off = play[region][0]
            peer[region] = [
                shift(preg(b, off, region), fx.Int64(par) * half) for b in bases
            ]
            peer[region + "_own"] = shift(preg(own, off, region), fx.Int64(par) * half)
        c = {
            "S": s,
            "tid": tid,
            "bid": bid,
            "lane": lane,
            "wave": wave,
            "rank": rank,
            "mb": mb,
            "put": mb.put,
            "poll": mb.poll,
            "red": env["red"],
            "sq": env["sq"],
            "rstd": env["rstd"],
            "xl": env["xl"],
            "act": sreg(scratch, lay["act"][0], "gurdy"),
            "tagged_qkv": True,  # read by the shared ``dk`` stages
            "swa_pair": swa_pair,
            "qkvp": sreg(scratch, lay["qkvp"][0], "qkvrdy"),
            "msq2": sreg(scratch, lay["msq2"][0], "msq2"),
        }
        res = scratch + fx.Int64(lay["res"][0])
        msq1 = sreg(scratch, lay["msq1"][0], "msq1")
        msq2 = c["msq2"]
        is_red = bid >= NW
        is_w = bid < NW
        rb = bid - NW  # a reducer's index
        on, tls = key.timeline, env["tls"]
        c["tl_on"], c["tls"] = on, tls
        stamp_begin(on, tls, tid, TL_POINTS)

        # Reducers' next-QKV weights (paired build); a dead template elsewhere.
        zero4q = fx.Vector.filled(4, 0, fx.Int32)
        qpre = [[zero4q, zero4q, zero4q, zero4q] for _ in range(gemv.chunks(QK_K)[0])]
        if slot > 0:
            # Issue O projection reads ahead of attention.
            # Issue the first gate/up loads after local attention work so
            # they do not compete with the initial O reads.
            o_n = HIDDEN * OK * 2
            g_n = 2 * inter * HIDDEN * 2
            d_n = HIDDEN * inter * 2
            rocdl.sched_barrier(0)
            if const_expr(swa_pair):
                # Split CTAs issue their O reads after the split (below).
                zero4 = fx.Vector.filled(4, 0, fx.Int32)
                oops = [[zero4, zero4, zero4, zero4]]
                oops1 = [[zero4, zero4, zero4, zero4]]
                if bid >= SW_K:
                    oops = native_d(
                        lane,
                        wave,
                        stack_word(table, idx + COLUMN["w_o"]),
                        o_n,
                        bid * ROWS,
                        OK,
                        is_w,
                    )
                    oops1 = native_d(
                        lane,
                        wave,
                        stack_word(table, idx + COLUMN["w_o"]),
                        o_n,
                        (bid + NW) * ROWS,
                        OK,
                        is_w,
                    )
            else:
                oops = native(
                    lane,
                    wave,
                    stack_word(table, idx + COLUMN["w_o"]),
                    o_n,
                    bid * ROWS,
                    OK,
                    is_w,
                )
                oops1 = native(
                    lane,
                    wave,
                    stack_word(table, idx + COLUMN["w_o"]),
                    o_n,
                    (bid + NW) * ROWS,
                    OK,
                    is_w,
                )
            rocdl.sched_barrier(0)
            # All 16 head producers of the previous stage publish the current
            # row's mailbox tag, after draining both Q and KV writes.
            if const_expr(not swa_pair):  # noqa: SIM102 - compile-time guard
                if bid >= NW:
                    wait_flags(c, sreg(scratch, STACK_STRIDE - 2048, "qkvrdy"), NHEAD)
            sa = {
                "query": stack_word(table, idx + COLUMN["query"]),
                "cache": stack_word(table, idx + COLUMN["cache"]),
                "cache_s0": uniform(
                    fx.ptr_load(table + 2 * (idx + COLUMN["cache_s0"]))
                ),
                "cache_s1": uniform(
                    fx.ptr_load(table + 2 * (idx + COLUMN["cache_s1"]))
                ),
                "cache_s2": uniform(
                    fx.ptr_load(table + 2 * (idx + COLUMN["cache_s2"]))
                ),
                "cache_bs": uniform(
                    fx.ptr_load(table + 2 * (idx + COLUMN["cache_bs"]))
                ),
                "bt": stack_word(table, idx + COLUMN["bt"]),
                "sl": stack_word(table, idx + COLUMN["sl"]),
                "qsl": stack_word(table, idx + COLUMN["qsl"]),
                "pending": sreg(scratch, STACK_STRIDE - 2048, "qkvrdy"),
                "po": scratch + fx.Int64(lay["po"][0]),
                "pml": sreg(scratch, lay["pml"][0], "srdy"),
                "y": sreg(scratch, lay["y"][0], "ardy"),
            }
            if const_expr(swa_pair):
                sa["qmb"] = sreg(scratch, lay["qmb"][0], "qkvrdy")
                sa["kvmb"] = sreg(scratch, lay["kvmb"][0], "qkvrdy")
            swa_front(c, key, stack_word(table, idx + COLUMN["attn"]), sa)
            if const_expr(swa_pair):
                rocdl.sched_barrier(0)
                if bid < SW_K:
                    # The split CTAs' O tiles were loaded in the previous slot.
                    oops = [
                        [
                            fx.Vector.from_elements(
                                [ocar[4 * q + e] for e in range(4)], fx.Int32
                            )
                            for q in range(4)
                        ]
                    ]
                    oops1 = [
                        [
                            fx.Vector.from_elements(
                                [ocar[16 + 4 * q + e] for e in range(4)], fx.Int32
                            )
                            for q in range(4)
                        ]
                    ]
            # Most workers do no local SWA. Use their wait for the
            # combined attention rows to start loading gate/up weights.
            # Preserve the chunk order consumed by the gate/up MFMAs.
            rocdl.sched_barrier(0)
            if const_expr(nf12):
                gnf = stack_word(table, idx + COLUMN["w_gu"])
                gside = gu_nf12_side(lane, gnf, bid, is_w)
                gu_early = gu_nf12_planes(lane, wave, gnf, bid, is_w, 0, gu_early_steps)
                gdec = [[zero4q, zero4q, zero4q, zero4q] for _ in range(gu_early_steps)]
                if is_w:
                    # Decode the early steps in the Y wait: waves 0..3 before the
                    # barrier, waves 4..7 before their poll, whose first check
                    # waits on these loads anyway.
                    gdec = gu_nf12_decode(gu_early, gside, lane)
            else:
                gu_early = native_d(
                    lane,
                    wave,
                    stack_word(table, idx + COLUMN["w_gu"]),
                    g_n,
                    bid * ROWS,
                    HIDDEN,
                    is_w,
                    stop=gu_early_steps,
                )
            rocdl.sched_barrier(0)
            if is_w:
                if const_expr(swa_pair):
                    if wave >= 4:
                        _rows_store_w47(c, _attention_loads_w47(c, sa))
                    gpu.barrier()
                else:
                    rows_store(c, _attention_loads(c, sa), OK)
                acc_o = gemv.mfmas(lane, wave, c["xl"], OK + xpad, OK, s, oops)
                acc_o1 = gemv.mfmas(lane, wave, c["xl"], OK + xpad, OK, s, oops1)
                push_o_tiles(c, acc_o, acc_o1, bid, peer["ar1"])
            stamp(on, tls, tid, 1)

            # ---- reducers: AR1 + residual -> RES, MSQ1
            if is_red:
                _clear_act(c, rb)
                ar_reduce(
                    c,
                    rb,
                    peer["ar1_own"],
                    stack_word(table, idx + COLUMN["res_in"]),
                    CM_DEV,
                    res,
                    msq1,
                )
            stamp(on, tls, tid, 2)

            # ---- workers: the gate_up weights in flight over the MSQ1 wait,
            # then the normed rows, gate_up -> ACT and down projection.
            if is_w:
                if const_expr(nf12):
                    gtail = gu_nf12_planes(
                        lane,
                        wave,
                        gnf,
                        bid,
                        is_w,
                        gu_early_steps,
                        gemv.chunks(HIDDEN)[0],
                    )
                else:
                    gops = gu_early + native_d(
                        lane,
                        wave,
                        stack_word(table, idx + COLUMN["w_gu"]),
                        g_n,
                        bid * ROWS,
                        HIDDEN,
                        is_w,
                        start=gu_early_steps,
                    )
                pn = stack_word(table, idx + COLUMN["w_pn"])
                # As in stage_native, clamp both prefetches independently
                # of the live predicate. Residual loads follow wait_rstd.
                j = fx.min(tid, 447) * 8
                pn0 = norm_word(pn, j)
                pn1 = norm_word(pn, j + 3584)
                rocdl.sched_barrier(0)
                if const_expr(swa_pair):
                    down_first = native_d(
                        lane,
                        wave,
                        stack_word(table, idx + COLUMN["w_d"]),
                        d_n,
                        bid * ROWS,
                        inter,
                        is_w,
                        stop=1,
                    )
                    rocdl.sched_barrier(0)
                if const_expr(swa_pair):
                    if const_expr(nf12):
                        # The tail lands in the AR1 window. Waves 4..7 idle in the
                        # MSQ1 wait; waves 0..3 poll right after the decode.
                        gops = gdec + gu_nf12_decode(gtail, gside, lane)
                    gu_rows_early(c, msq1, key.eps, res, pn0, pn1)
                else:
                    wait_rstd(c, msq1, key.eps)
                    stamp(on, tls, tid, 3)
                    gu_rows(c, res, pn0, pn1)
                rocdl.sched_barrier(0)
                # Start down reads after normalization. Limiting live
                # values leaves room for concurrent side-stream copies.
                # The other half issues after the ACT store. Only the plain
                # ACT path needs a vmcnt allowance for these later reads.
                if const_expr(swa_pair):
                    down_second = native_d(
                        lane,
                        wave,
                        stack_word(table, idx + COLUMN["w_d"]),
                        d_n,
                        (bid + NW) * ROWS,
                        inter,
                        is_w,
                        stop=1,
                    )
                else:
                    down_first, down_second = (
                        native_d(
                            lane,
                            wave,
                            stack_word(table, idx + COLUMN["w_d"]),
                            d_n,
                            bid * ROWS,
                            inter,
                            is_w,
                            stop=1,
                        ),
                        native_d(
                            lane,
                            wave,
                            stack_word(table, idx + COLUMN["w_d"]),
                            d_n,
                            (bid + NW) * ROWS,
                            inter,
                            is_w,
                            stop=1,
                        ),
                    )
                rocdl.sched_barrier(0)
                acc_g = gemv.mfmas(lane, wave, c["xl"], HIDDEN + xpad, HIDDEN, s, gops)
                dops, dops1 = (store_act_f if swa_pair else store_act)(
                    c,
                    acc_g,
                    bid,
                    inter,
                    lambda: (
                        down_first
                        + native_d(
                            lane,
                            wave,
                            stack_word(table, idx + COLUMN["w_d"]),
                            d_n,
                            bid * ROWS,
                            inter,
                            is_w,
                            start=1,
                        ),
                        down_second
                        + native_d(
                            lane,
                            wave,
                            stack_word(table, idx + COLUMN["w_d"]),
                            d_n,
                            (bid + NW) * ROWS,
                            inter,
                            is_w,
                            start=1,
                        ),
                    ),
                    2 * 4 * (gemv.chunks(inter)[0] - 1),
                )
                stamp(on, tls, tid, 5)

                # ---- down: every task's ACT, then both down tasks
                # Each poll checks the tag on the value it consumes.
                # rows_store still synchronizes the LDS tile before use.
                if const_expr(swa_pair):
                    if uniform(tid) >= 384:
                        _act_poll_w67(c, xpad)
                else:
                    actl = _act_loads(c, inter)
                stamp(on, tls, tid, 6)
                if const_expr(swa_pair):
                    gpu.barrier()
                else:
                    rows_store(c, actl, inter)
                stamp(on, tls, tid, 7)
                acc_d = gemv.mfmas(lane, wave, c["xl"], inter + xpad, inter, s, dops)
                if const_expr(swa_pair):
                    acc_d1 = gemv.mfmas(
                        lane, wave, c["xl"], inter + xpad, inter, s, dops1
                    )
                    push_o_tiles(c, acc_d, acc_d1, bid, peer["ar2"])
                else:
                    push_pair(c, acc_d, bid, peer["ar2"])
                    acc_d1 = gemv.mfmas(
                        lane, wave, c["xl"], inter + LDS_PAD, inter, s, dops1
                    )
                    push_pair(c, acc_d1, bid + NW, peer["ar2"])
                stamp(on, tls, tid, 8)

            # Add the residual and publish the second mean square.
            if is_red:
                if const_expr(swa_pair):  # noqa: SIM102 - compile-time guard
                    if slot < 5:
                        qpre = tiled_loads_dead(
                            lane,
                            wave,
                            stack_word(table, idx + COLUMN["w_qkv"]),
                            (bid ^ fx.Int32(QKV_XOR)) * ROWS,
                            QK_K,
                        )
                items = ar_reduce(
                    c,
                    rb,
                    peer["ar2_own"],
                    res,
                    CM_DEV,
                    stack_word(table, idx + COLUMN["res_out"]),
                    msq2,
                )
                stamp(on, tls, tid, 9)
                if slot == 5:
                    wait_rstd(c, msq2, key.out_eps)
                    stamp(on, tls, tid, 10)
                    for live, t, col, m0, m1 in items:
                        w = fx.Int32(
                            bo.buffer_load(
                                rsrc(stack_word(table, idx + COLUMN["w_nn"])),
                                col // 2,
                                vec_width=1,
                                dtype=T.i32,
                            )
                        )
                        w0, w1 = bf2_f32(w)
                        rs = fx.ptr_load(c["rstd"] + t)
                        if live:
                            bo.buffer_store(
                                bf16_pair(m0 * rs * w0, m1 * rs * w1),
                                rsrc(stack_word(table, idx + COLUMN["out"])),
                                (t * HIDDEN + col) // 2,
                            )
        else:
            # Compute the embeddings' sums of squares in the first iteration.
            if is_red:
                src = stack_word(table, idx + COLUMN["res_in"])
                if const_expr(gather):
                    # Slot zero has no attention output. Its attn word holds
                    # the int32 token IDs. Publish res_out before the MSQ tag,
                    # as ``dk.norm_parts`` does.
                    ids = stack_word(table, idx + COLUMN["attn"])
                    rows = stack_word(table, idx + COLUMN["res_out"])
                    norm_parts(c, rb, src, msq2, ids, rows)
                else:
                    norm_parts(c, rb, src, msq2)

        onext = fx.Vector.filled(32, 0, fx.Int32)
        if const_expr(swa_pair):
            rocdl.sched_barrier(0)
            if (bid < SW_K) & (slot < 5):
                nxt = (slot + 1) * len(STACK_COLS)
                on0 = native_d(
                    lane,
                    wave,
                    stack_word(table, nxt + COLUMN["w_o"]),
                    HIDDEN * OK * 2,
                    bid * ROWS,
                    OK,
                    is_w,
                )
                on1 = native_d(
                    lane,
                    wave,
                    stack_word(table, nxt + COLUMN["w_o"]),
                    HIDDEN * OK * 2,
                    (bid + NW) * ROWS,
                    OK,
                    is_w,
                )
                onext = fx.Vector.from_elements(
                    [v[e] for v in on0[0] + on1[0] for e in range(4)], fx.Int32
                )
            rocdl.sched_barrier(0)
        if slot < 5:
            stage_native(
                c,
                key,
                {
                    "in_stack": True,
                    "src": stack_word(table, idx + COLUMN["res_out"]),
                    "src_cm": 0 if swa_pair else CM_DEV,
                    "w_nn": stack_word(table, idx + COLUMN["w_nn"]),
                    "w_qkv": stack_word(table, idx + COLUMN["w_qkv"]),
                    "w_qn": stack_word(table, idx + COLUMN["w_qn"]),
                    "w_kn": stack_word(table, idx + COLUMN["w_kn"]),
                    "cos_sin": stack_word(table, idx + COLUMN["cos_sin"]),
                    "positions": stack_word(table, idx + COLUMN["positions"]),
                    "slots": stack_word(table, idx + COLUMN["slots"]),
                    "kv": stack_word(table, idx + COLUMN["kv"]),
                    "kv_s0": uniform(fx.ptr_load(table + 2 * (idx + COLUMN["kv_s0"]))),
                    "kv_s1": uniform(fx.ptr_load(table + 2 * (idx + COLUMN["kv_s1"]))),
                    "kv_s2": uniform(fx.ptr_load(table + 2 * (idx + COLUMN["kv_s2"]))),
                    "kv_bs": uniform(fx.ptr_load(table + 2 * (idx + COLUMN["kv_bs"]))),
                    "q_out": stack_word(table, idx + COLUMN["q_out"]),
                    **(
                        {
                            "mb_next": Mailbox(
                                tag + 1, health, alarm, region_ids(REGIONS)
                            ),
                            "qmb_next": sreg(
                                scratch, STACK_STRIDE + lay["qmb"][0], "qkvrdy"
                            ),
                            "kvmb_next": sreg(
                                scratch, STACK_STRIDE + lay["kvmb"][0], "qkvrdy"
                            ),
                        }
                        if swa_pair
                        else {}
                    ),
                },
                qpre if swa_pair else None,
                (is_red & (slot > 0)) if swa_pair else None,
            )

            # Publish only after Q/K/V stores have drained. The next slot
            # waits on the same 16 tags.
            start = QKV_FINISH
            ready = bid >= start
            ready = ready & (bid < start + NHEAD)
            if ready:
                notify = Mailbox(tag + 1, health, alarm, region_ids(REGIONS))
                signal = sreg(scratch, 2 * STACK_STRIDE - 2048, "qkvrdy")
                publish(notify.put, signal, bid - start, fx.Int32(1), tid == 0)
        gpu.barrier()
        return onext

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def stack_kernel(
        table: Int64,
        workspace: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        health: Int64,
        alarm: Int64,
        layers: Int32,
    ):
        _ = keyed
        tid = fx.thread_idx.x
        alloc = fx.SharedAllocator()
        lds = alloc.allocate(Lds).peek()
        tab = lds.tab.ptr
        # Own one private step counter per workgroup. Slot zero
        # forms the first QKV and never uses O projection weights,
        # so its w_o entry can broadcast the step at the table barrier.
        # The Markov sampler reads the public scalar after this launch.
        if tid == 0:
            step = ld_i32(workspace + fx.Int64(EPOCH_BYTES_OFFSET), fx.block_idx.x) + 1
            fx.ptr_store(step, tab + 2 * COLUMN["w_o"])
        if (tid == 1) & (fx.block_idx.x == 0):
            bo.buffer_store(ld_i32(epoch, 0) + 1, rsrc(epoch), 0)
        if (tid < STACK_WORDS) & (tid != COLUMN["w_o"]):
            x = fx.Vector(
                bo.buffer_load(rsrc(table), 2 * tid, vec_width=2, dtype=T.i32)
            )
            fx.ptr_store(x[0], tab + 2 * tid)
            fx.ptr_store(x[1], tab + 2 * tid + 1)
        gpu.barrier()
        env = {
            "w64": uniform(tid),
            "bid": fx.block_idx.x,
            "workspace": workspace,
            "table": tab,
            "peers": peers,
            "rank": rank,
            "health": health,
            "alarm": alarm,
            "red": lds.red.ptr,
            "sq": lds.sq.ptr,
            "rstd": lds.rstd.ptr,
            "xl": lds.xl.ptr,
            "tls": lds.tls.ptr,
        }
        env["step"] = uniform(fx.ptr_load(tab + 2 * COLUMN["w_o"]))
        slot = fx.Int32(0)
        if const_expr(swa_pair):
            ocar = fx.Vector.filled(32, 0, fx.Int32)
            while slot <= layers:
                ocar = iteration(env, slot, ocar)
                slot = slot + 1
        else:
            while slot <= layers:
                iteration(env, slot)
                slot = slot + 1
        if tid == 0:
            bo.buffer_store(
                fx.ptr_load(tab + 2 * COLUMN["w_o"]),
                rsrc(workspace + fx.Int64(EPOCH_BYTES_OFFSET)),
                fx.block_idx.x,
            )

    @flyc.jit
    def launch_stack(
        table: Int64,
        workspace: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        health: Int64,
        alarm: Int64,
        layers: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        stack_kernel(
            table, workspace, peers, rank, epoch, health, alarm, layers
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    _STACK_BUILDS[cache_key] = launch_stack
    return launch_stack


class DraftStack:
    """Static packed weights and private scratch for one serial TP8 runner."""

    def __init__(
        self,
        runner,
        key: DraftPostBuild,
        weights,
        *,
        gather=False,
        advance=False,
        tagged_qkv=False,
    ):
        assert len(weights) == 5
        self.key = key
        self.runner = runner
        self.advance = advance
        # Both signatures alternate on a single workspace and epoch.
        self.tagged_qkv = tagged_qkv
        self.fn = build_stack(key, advance=advance, tagged_qkv=tagged_qkv)
        self.embed_fn = (
            build_stack(key, gather=True, advance=advance, tagged_qkv=tagged_qkv)
            if gather
            else None
        )
        self.weights = []
        self.qkv = []
        for w in weights:
            gu = w["w_gu"]
            # Each gate/up worker owns eight rows of each projection.
            interleaved = gu.view(2, -1, 8, HIDDEN).transpose(0, 1).reshape_as(gu)
            self.weights.append(
                dict(
                    w_o=pack(w["w_o"]),
                    w_pn=w["w_pn"],
                    w_gu=pack(interleaved),
                    w_d=pack(w["w_d"]),
                    w_nn=w["w_nn"],
                )
            )
            self.qkv.append(pack(w["w_qkv"]))
        device = runner.epoch.device
        from vllm.models.kimi_k3.amd.specialized_decode.runtime import ucmem

        # K31_UC_SCRATCH=1: every device-scope mailbox the stack polls lives here.
        self.workspace = ucmem.hand_off_zeros(6 * STACK_STRIDE, device)
        shape = (key.tokens, HIDDEN)
        self.out = torch.empty(shape, device=device, dtype=torch.bfloat16)
        self.res = [torch.empty_like(self.out) for _ in weights]
        self.ao = [
            torch.empty(
                key.tokens, Q_HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16
            )
            for _ in weights
        ]
        self.queries = [torch.empty_like(a) for a in self.ao]
        self.tables: dict = {}
        self.captured_hosts: list[torch.Tensor] = []
        # NF12 gate/up copies read by an nf12 embed_fn.
        self.nf12: list[torch.Tensor] | None = None

    def pack_nf12(self):
        """Pack every layer's gate/up as lossless NF12 (CPU, bit-exact per rank)."""
        from vllm.models.kimi_k3.amd.specialized_decode.runtime import nf12_stack

        self.nf12 = nf12_stack.pack_layers(self.weights, self.workspace.device)
        return sum(b.numel() for b in self.nf12)

    def compile(self):
        """Warm the single kernel signature before any rank enters the launch."""
        old = os.environ.get("COMPILE_ONLY")
        os.environ["COMPILE_ONLY"] = "1"
        try:
            self.fn(*[0] * 8, stream=torch.cuda.current_stream())
            if self.embed_fn is not None:
                self.embed_fn(*[0] * 8, stream=torch.cuda.current_stream())
        finally:
            if old is None:
                del os.environ["COMPILE_ONLY"]
            else:
                os.environ["COMPILE_ONLY"] = old

    def _table(self, embedding, w_first, head, metadata, lookup=None, *, nf12=False):
        # Slot 0 forms the first head. Slots 1..5 consume the preceding head
        # and form the next one, ending with the final norm in slot 5.
        rows = []
        for slot in range(6):
            row: dict = dict.fromkeys(STACK_COLS, 0)
            if slot == 0:
                row.update(res_in=embedding, res_out=embedding, w_nn=w_first)
                if lookup is not None:
                    weight, ids = lookup
                    row.update(res_in=weight, attn=ids)
            else:
                i = slot - 1
                h = head[i]
                kv = h["kv"]
                bt, sl, qsl = metadata[i]
                row.update(
                    attn=self.ao[i],
                    res_in=embedding if i == 0 else self.res[i - 1],
                    res_out=self.res[i],
                    out=self.out,
                    query=h["q_out"],
                    cache=kv,
                    cache_bs=kv.shape[2],
                    ks=0,
                    vs=0,
                    bt=bt,
                    sl=sl,
                    qsl=qsl,
                    **self.weights[i],
                )
                if nf12:
                    row["w_gu"] = self.nf12[i]  # type: ignore[index]
                for j in range(3):
                    row[f"cache_s{j}"] = kv.stride(j)
            if slot < 5:
                row.update(head[slot])
                row["k_scale"] = row["v_scale"] = 0
                row["w_qkv"] = self.qkv[slot]
                kv = row["kv"]
                row["kv_bs"] = kv.shape[2]
                for j in range(3):
                    row[f"kv_s{j}"] = kv.stride(j)
            rows.append(
                tuple(
                    v if isinstance(v, int) else v.data_ptr()
                    for v in (row[k] for k in STACK_COLS)
                )
            )
        stamp = tuple(rows)
        if stamp in self.tables:
            return self.tables[stamp]
        # Never overwrite a table referenced by an earlier graph. When
        # capture sees new addresses, retain its pinned source for replay.
        device = self.workspace.device
        if torch.cuda.is_current_stream_capturing():
            host = torch.tensor(rows, device="cpu", dtype=torch.long, pin_memory=True)
            self.captured_hosts.append(host)
            return host.to(device, non_blocking=True)
        table = torch.tensor(rows, device=device, dtype=torch.long)
        if len(self.tables) < 4:
            self.tables[stamp] = table
        return table

    def forward(self, embedding, w_first, head, metadata, *, lookup=None):
        fn = self.fn if lookup is None else self.embed_fn
        assert fn is not None
        table = self._table(
            embedding,
            w_first,
            head,
            metadata,
            lookup,
            nf12=self.nf12 is not None and fn is self.embed_fn,
        )
        r = self.runner
        _run_compiled(
            fn,
            table.data_ptr(),
            self.workspace.data_ptr(),
            r.peer_table.data_ptr(),
            r.rank,
            r.epoch.data_ptr(),
            r.health.data_ptr(),
            r.alarm,
            5,
            torch.cuda.current_stream(),
        )
        return self.out

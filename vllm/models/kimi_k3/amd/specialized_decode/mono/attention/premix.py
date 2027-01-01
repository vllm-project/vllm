# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compute static AttnRes at DSA entry or after the first K1 block write.

For each token let A be the FP32 sum of immutable blocks weighted by
exp(logit - static_max), and D the sum of those weights. The prefix P
only becomes available after the TP reduction. With a and b the two
exponentials relative to the joint maximum, the mixed row is

    Y = (a A + b P) / (a D + b).

Fold the denominator into the RMS epsilon. Compute the squared norm
of the numerator from ||A||², <A,P>, ||P||² in the same poll that
collects the prefix logit. This removes the second cross-CTA reduction
unless cancellation makes the squared norm unreliable. The prefix
update and BF16 output retain their original ownership and formats.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import (
    GSL,
    HIDDEN,
    MSQ0,
    ahead_all,
    ahead_index,
    ahead_logit,
    ahead_pair,
    ahead_read,
    ar8_col,
    ar8_dt,
    ar8_raw,
    ar8_sq,
    ar8_val,
    bf4_words,
    bf16r,
    f4,
    f32_of,
    native_ix,
    raw4,
    sum_polled,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import (
    NA as NA_EXIT,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    CM_DEV,
    ballot,
    butterfly,
    hw_exp2,
    hw_rsq,
    lane_gather,
    ordered_sum,
    rsrc,
    traced,
    uniform,
    unlikely,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.sync import (
    publish,
    shift,
)

# A private FP32 tile followed by 56 x 8 pairs of tagged FP32 moments.
ROW_BYTES = 8 * HIDDEN * 4
STRIDE = 1 << 18
# Seven basis panels share this layout. At seams 2..6 a writing join can
# use the gap after the tagged moments for eight tagged logits per token.
LOGIT_OFFSET = ROW_BYTES + 56 * 8 * 2 * 8
assert LOGIT_OFFSET % 256 == 0 and LOGIT_OFFSET + 8 * 8 * 8 <= STRIDE


@traced
def prepare(
    a,
    red,
    ahead,
    put_words,
    t,
    lane,
    wave,
    nb,
    baseptr,
):
    # Static logits with existing source order. Keep the raw operands live.
    cols = [ar8_col(wave, lane, it) for it in range(2)]
    vals = [[fx.Vector.filled(4, 0, fx.Int32) for it in range(2)] for src in range(nb)]
    if wave < 7:
        norm = [ar8_raw(a["ares_nw"], col) for col in cols]
        query = [ar8_raw(a["ares_qk"], col) for col in cols]
        vals = [
            [
                ar8_raw(a["blocks"], t * a["blk_sm"] + src * a["blk_sr"] + col)
                for col in cols
            ]
            for src in range(nb)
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
        _store_weights(z, lane, red, nb)
    _publish_basis(red, ahead, put_words, t, lane, wave, nb, baseptr, cols, vals)


@traced
def prepare_append(
    a, red, ahead, seed, poll, put_words, t, lane, wave, nb, baseptr, remat=False
):
    """Consume immutable logits once. Form the complete basis in original order."""
    cols = [ar8_col(wave, lane, it) for it in range(2)]
    vals = [[fx.Vector.filled(4, 0, fx.Int32) for it in range(2)] for src in range(nb)]
    old = fx.Float32(0.0)
    if wave < 7:
        norm = [ar8_raw(a["ares_nw"], col) for col in cols]
        query = [ar8_raw(a["ares_qk"], col) for col in cols]
        # Prioritize the sole new block on the serial logit path.
        appended = [
            ar8_raw(a["blocks"], t * a["blk_sm"] + (nb - 1) * a["blk_sr"] + col, CM_DEV)
            for col in cols
        ]
        vals = [
            [
                ar8_raw(a["blocks"], t * a["blk_sm"] + src * a["blk_sr"] + col)
                for col in cols
            ]
            for src in range(nb - 1)
        ] + [appended]
        for it in range_constexpr(2):
            v = [ar8_val(appended[it], k) for k in range(8)]
            ss = ar8_sq(v)
            dt = ar8_dt(v, norm[it], query[it])
            if lane % 16 == 0:
                at = (cols[it] // 128) * 2
                fx.ptr_store(ss, red + at)
                fx.ptr_store(dt, red + at + 1)
    if wave == 7:
        # Duplicate the last old source for excess lanes so every poll
        # has a producer, including when there is only one old block.
        old = f32_of(poll([(seed, t * 8 + fx.min(lane % 8, nb - 2), 1)])[0][0])
    gpu.barrier()
    if wave == 7:
        base = lane // 8 * 7 * 2
        s0 = fx.ptr_load(red + base)
        d0 = fx.ptr_load(red + base + 1)
        for k in range_constexpr(1, 7):
            s0 = s0 + fx.ptr_load(red + base + k * 2)
            d0 = d0 + fx.ptr_load(red + base + k * 2 + 1)
        # Materialize the same FP32 epsilon and integer zero at their
        # uses on relay writers to shorten live ranges across the append.
        if const_expr(remat):
            eps = fx.Float32(
                llvm.inline_asm(
                    T.f32, [], "v_mov_b32 $0, 0x3727c5ac", "=v", has_side_effects=True
                )
            )
            z1 = ahead_logit(ahead_all(s0, lane), ahead_all(d0, lane), eps)
        else:
            z1 = ahead_logit(ahead_all(s0, lane), ahead_all(d0, lane), 1.0e-5)
        # Lanes 0..7 see exactly the production values including the masked
        # duplicates of the last source. The upper groups never publish.
        z = (lane % 8 < nb - 1).select(old, z1)
        if lane < nb - 1:
            # One reader wave per token. The final preparation drain covers
            # these stores before publishing either word of the ready header.
            if const_expr(remat):
                zero = fx.Int32(
                    llvm.inline_asm(
                        T.i32, [], "v_mov_b32 $0, 0", "=v", has_side_effects=True
                    )
                )
                clear = fx.Vector.filled(2, zero, fx.Int32)
            else:
                clear = fx.Vector.filled(2, 0, fx.Int32)
            bo.buffer_store(
                clear,
                rsrc(baseptr),
                LOGIT_OFFSET // 4 + (t * 8 + lane) * 2,
                cache_modifier=CM_DEV,
            )
        _store_weights(z, lane, red, nb)
    _publish_basis(red, ahead, put_words, t, lane, wave, nb, baseptr, cols, vals)


@traced
def _store_weights(z, lane, red, nb):
    peak = butterfly(z, (4, 2, 1), fx.max)
    e = (lane % 8 < nb).select(hw_exp2(z - peak), fx.Float32(0.0))
    den = butterfly(e, (4, 2, 1))
    if lane < nb:
        fx.ptr_store(e, red + 1536 + lane)
    if lane == 0:
        fx.ptr_store(peak, red + 1544)
        fx.ptr_store(den, red + 1545)


@traced
def _publish_basis(red, ahead, put_words, t, lane, wave, nb, baseptr, cols, vals):
    gpu.barrier()
    if wave < 7:
        weights = [fx.ptr_load(red + 1536 + j) for j in range(nb)]
        for it in range_constexpr(2):
            for q in range_constexpr(2):
                vec = [fx.Float32(0.0) for _ in range(4)]
                for src in range_constexpr(nb):
                    vec = [
                        vec[k] + weights[src] * ar8_val(vals[src][it], 4 * q + k)
                        for k in range(4)
                    ]
                bo.buffer_store(
                    fx.Vector.from_elements(vec, fx.Float32),
                    rsrc(baseptr),
                    t * HIDDEN + cols[it] + 4 * q,
                    cache_modifier=CM_DEV,
                )
    # Drain every writer before wave 7 publishes the two tagged words.
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if (wave == 7) & (lane == 0):
        peak = fx.ptr_load(red + 1544)
        den = fx.ptr_load(red + 1545)
        put_words(ahead, t * 2, [peak.bitcast(fx.Int32), den.bitcast(fx.Int32)])
    gpu.barrier()


@traced
def loads(c, task, prime=False):
    tid, a = c["tid"], c["args"]
    out = fx.Vector.filled(12, 0, fx.Int32)
    if tid < 256:
        t, cc = tid // 32, (tid % 32) * 4
        col = task * 128 + cc
        # Both words follow the producer drain, every reader checks them.
        c["poll"]([(c["ahead"], 2 * t, 2)])
        mix = fx.Vector(
            bo.buffer_load(
                rsrc(c["basis"]),
                t * HIDDEN + col,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        data = [
            raw4(a["prefix"], t * HIDDEN + col),
            raw4(a["ares_nw"], col),
            raw4(a["ares_qk"], col),
            raw4(a["in_nw"], col),
        ]
        out = fx.Vector.from_elements(
            [mix[j] for j in range(4)] + [v[j] for v in data for j in range(2)],
            fx.Int32,
        )
    if const_expr(prime):  # noqa: SIM102 - compile-time guard
        # Wave 5 uses the same immutable peak and denominator in finish().
        # Keep the producer checks above for the independent basis readers.
        if (tid // 64) == 5:
            pair = c["poll"]([(c["ahead"], 2 * (tid % 8), 2)])[0]
            out = fx.Vector.from_elements(
                [pair[0], pair[1]] + [fx.Int32(0) for _ in range(10)], fx.Int32
            )
    return out


def _square(v):
    return v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]


def _mixed_norm(a, b, ss, cross, sq):
    diag = a * a * sq + b * b * ss
    mid = fx.Float32(2.0) * a * b * cross
    total = diag + mid
    valid = (total > fx.Float32(0.25) * (diag + abs(mid))) & (
        total < fx.Float32(3.0e38)
    )
    # Lanes 0..7 own the eight tokens. All slices reduce in the same
    # order, so either all 56 slices redo MSQ or none do.
    return total, (ballot(valid) & fx.Int64(255)) == fx.Int64(255)


def _combine_moments(c, red, lane):
    at = lane % 8
    a, b, den, ss, cross, sq = [
        fx.ptr_load(red + j * 8 + at) for j in (0, 1, 2, 4, 5, 6)
    ]
    total, ok = _mixed_norm(a, b, ss, cross, sq)
    r = hw_rsq(total * fx.Float32(1.0 / HIDDEN) + fx.Float32(c["out_eps"]) * den * den)
    return r, ok


def _sleep_active(cycles):
    # Scalar instructions still execute when no vector lanes are active.
    llvm.inline_asm(
        None,
        [],
        f"s_cbranch_execz 1\ns_sleep {cycles}",
        "~{memory}",
        has_side_effects=True,
    )


@traced
def _pace_moments(task, after_o, cross):
    """Delay the first sweep only. The existing tagged polls ensure readiness."""
    rocdl.sched_barrier(0)
    if const_expr(after_o):
        # After O the low-numbered CTAs usually reach the first poll early.
        if task < 20:
            _sleep_active(16)
        if task < 40:
            _sleep_active(12)
        _sleep_active(16 if cross else 12)
    else:
        _sleep_active(28 if cross else 24)
    rocdl.sched_barrier(0)


@traced
def finish(c, task, ld, split_blocks=0, pace=0, after_o=False, prime=False, seam=0):
    tid, lane, wave, a, red = c["tid"], c["lane"], c["wave"], c["args"], c["red"]
    t, cc = tid // 32, (tid % 32) * 4
    col = task * 128 + cc
    snap = c.get("snapshot")
    rs = c.get("reset_rt")
    block_store = bool(
        c.get("ar_write", 0) and "bw" in c and not c.get("skip_block", False)
    )
    split = split_blocks
    # RunBuild.seam9031 bit 4: the MSQ-fallback test goes through unlikely
    ul = bool(seam & 4)
    k2_regs = c.get("k2_regs", 0)
    router_x = c.get("router_x", False)
    tag_x, native, xp = (
        c.get("tag_x", False),
        c.get("native_x", False),
        c.get("xpad", 1),
    )
    vv = fx.Vector.filled(4, 0.0, fx.Float32)
    z = [f32_of(ld[j]) for j in range(4)]
    if tid < 256:
        pre, w, q = [f4(ahead_pair(ld, j)) for j in range(2, 5)]
        delta = [fx.ptr_load(c["delta_lds"] + t * 128 + cc + j) for j in range(4)]
        v = [bf16r(pre[j] + delta[j]) for j in range(4)]
        if const_expr(rs is not None):
            # The K2 after the append starts a fresh prefix from its BF16 delta.
            v = [(rs != 0).select(delta[j], v[j]) for j in range(4)]
        packed = bf4_words(v)
        vv = fx.Vector.from_elements(v, fx.Float32)
        bo.buffer_store(packed, rsrc(a["prefix"]), (t * HIDDEN + col) // 2)
        if const_expr(block_store):  # noqa: SIM102
            if c["bw"] != 0:
                bo.buffer_store(
                    packed,
                    rsrc(a["blocks"]),
                    (t * a["blk_sm"] + (c["NB"] - 1) * a["blk_sr"] + col) // 2,
                    cache_modifier=CM_DEV,
                )
        if const_expr(snap is not None):  # noqa: SIM102 - compile-time guard
            if snap:
                bo.buffer_store(packed, rsrc(a["delta"]), (t * HIDDEN + col) // 2)
        ss = _square(v)
        dt = (
            v[0] * (w[0] * q[0])
            + v[1] * (w[1] * q[1])
            + v[2] * (w[2] * q[2])
            + v[3] * (w[3] * q[3])
        )
        ss = ordered_sum(c, ss, (16, 8, 4, 2, 1))
        dt = ordered_sum(c, dt, (16, 8, 4, 2, 1))
        at = ahead_index(task, t) * 2
        if cc == 0:
            c["put_words"](c["part"], at, [ss.bitcast(fx.Int32), dt.bitcast(fx.Int32)])
        az = z[0] * v[0] + z[1] * v[1] + z[2] * v[2] + z[3] * v[3]
        az = ordered_sum(c, az, (16, 8, 4, 2, 1))
        zz = ordered_sum(c, _square(z), (16, 8, 4, 2, 1))
        if cc == 0:
            c["put_words"](c["cross"], at, [az.bitcast(fx.Int32), zz.bitcast(fx.Int32)])
    # With split polls, wave 4 gathers cross moments while wave 5
    # computes the prefix logit. Keep the same seven-term folds.
    if wave == 5:
        spec = [(c["part"], 2 * ahead_read(k, lane), 2) for k in range(GSL)]
        spec = spec + [(c["ahead"], (lane % 8) * 2, 2)]
        if const_expr(not split):
            spec = spec + [(c["cross"], 2 * ahead_read(k, lane), 2) for k in range(GSL)]
        if const_expr(pace or prime):
            _pace_moments(task, after_o, False)
        if const_expr(prime):
            assert split and GSL == 7
            got = c["poll"](spec[:GSL], batch=8) + [[ld[0], ld[1]]]
        else:
            got = c["poll"](spec, batch=8)
        ss = sum_polled(got[:7])
        dt = f32_of(got[0][1])
        for k in range_constexpr(1, 7):
            dt = dt + f32_of(got[k][1])
        ss = ahead_all(ss, lane)
        logit = ahead_logit(ss, ahead_all(dt, lane), c["eps"])
        peak, den = f32_of(got[7][0]), f32_of(got[7][1])
        m = fx.max(peak, logit)
        x1 = hw_exp2(peak - m)
        x2 = hw_exp2(logit - m)
        denom = x1 * den + x2
        if const_expr(split):
            if lane < 8:
                fx.ptr_store(x1, red + lane)
                fx.ptr_store(x2, red + 8 + lane)
                fx.ptr_store(denom, red + 16 + lane)
                fx.ptr_store(ss, red + 32 + lane)
        else:
            cross = ahead_all(sum_polled(got[8:]), lane)
            sq = f32_of(got[8][1])
            for k in range_constexpr(1, 7):
                sq = sq + f32_of(got[8 + k][1])
            sq = ahead_all(sq, lane)
            total, all_ok = _mixed_norm(x1, x2, ss, cross, sq)
            if lane == 0:
                fx.ptr_store(all_ok.select(fx.Float32(0.0), fx.Float32(1.0)), red + 64)
            r = hw_rsq(
                total * fx.Float32(1.0 / HIDDEN)
                + fx.Float32(c["out_eps"]) * denom * denom
            )
            if lane < 8:
                fx.ptr_store(x1, red + lane)
                fx.ptr_store(x2, red + 8 + lane)
                fx.ptr_store(denom, red + 16 + lane)
                fx.ptr_store(r, red + 24 + lane)
    if const_expr(split):
        if wave == 4:
            xspec = [(c["cross"], 2 * ahead_read(k, lane), 2) for k in range(GSL)]
            if const_expr(pace or prime):
                _pace_moments(task, after_o, True)
            res = c["poll"](xspec, batch=8)
            az = ahead_all(sum_polled(res), lane)
            zz = f32_of(res[0][1])
            for h in range_constexpr(1, 7):
                zz = zz + f32_of(res[h][1])
            zz = ahead_all(zz, lane)
            if lane < 8:
                fx.ptr_store(az, red + 40 + lane)
                fx.ptr_store(zz, red + 48 + lane)
        gpu.barrier()
        token = tid // 32 % 8
        if const_expr(split == 4):
            if wave == 6:
                nr, ok = _combine_moments(c, red, lane)
                if lane == 0:
                    fx.ptr_store(ok.select(fx.Float32(0.0), fx.Float32(1.0)), red + 64)
                if lane < 8:
                    fx.ptr_store(nr, red + 24 + lane)
            gpu.barrier()
            r0 = fx.ptr_load(red + 24 + token)
            fallback = uniform(fx.ptr_load(red + 64).bitcast(fx.Int32)) != 0
        else:
            nr, ok = _combine_moments(c, red, lane)
            fallback = ok == False  # noqa: E712 - device comparison
            r0 = f32_of(lane_gather(nr.bitcast(fx.Int32), token))
        a0 = fx.ptr_load(red + token)
        b0 = fx.ptr_load(red + 8 + token)
        d = fx.ptr_load(red + 16 + token)
    else:
        gpu.barrier()
        token = tid // 32 % 8
        a0 = fx.ptr_load(red + token)
        b0 = fx.ptr_load(red + 8 + token)
        d = fx.ptr_load(red + 16 + token)
        r0 = fx.ptr_load(red + 24 + token)
        fallback = uniform(fx.ptr_load(red + 64).bitcast(fx.Int32)) != 0
    y = [z[j] * a0 + vv[j] * b0 for j in range(4)]
    fb = fallback
    if const_expr(ul):
        fb = unlikely(fb)
    if fb:
        y = [y[j] / d for j in range(4)]
        if tid < 256:
            mss = ordered_sum(c, _square(y), (16, 8, 4, 2, 1))
            if cc == 0:
                c["put"](c["msq"], ahead_index(task, t), mss)
        if wave == 6:
            parts = c["poll"]([(c["msq"], ahead_read(k, lane), 1) for k in range(GSL)])
            fx.ptr_store(sum_polled(parts), red + MSQ0 + lane)
        gpu.barrier()
        tot = fx.ptr_load(red + MSQ0 + token)
        for g in range_constexpr(1, 8):
            tot = tot + fx.ptr_load(red + MSQ0 + g * 8 + token)
        r0 = hw_rsq(tot * fx.Float32(1.0 / HIDDEN) + fx.Float32(c["out_eps"]))
    if tid < 256:
        wn = f4(ahead_pair(ld, 5))
        y = [y[j] * r0 * wn[j] for j in range(4)]
        xw = bf4_words(y)
        at = native_ix(task, t, cc) // 2 if native else (t * HIDDEN + col) // 2
        # Direct router reads use the same native plane as SGU and LAT.
        # Their original drained XRDY publication remains in place.
        if const_expr(tag_x and k2_regs != 2 and not router_x):
            c["put_words"](c["xt"], at, [xw[0], xw[1]])
        # Match stage_mix. Only XT is row-major on the register path.
        put_at = native_ix(task, t, cc) // 2 if k2_regs else at
        bo.buffer_store(xw, rsrc(c["xbuf"]), put_at, cache_modifier=CM_DEV)
    publish(c["put"], c["xrdy"], task * xp, fx.Int32(1), tid == 0)
    gpu.barrier()


# ------------------------------------------------- analytic exit (K31_AR_GRAM)
# The scored DSA exit's AttnRes seam keeps its plain static logits
# (kda.ahead_static at entry) and finishes like a premix seam. PART pairs
# [0, 896) carry (SS, DT), pairs [896, 1792) (AZ, ZZ), both in ahead_index
# order. The exit's PART region holds NA * 8 * (NB + 1) * 2 >= 1792 pairs.
EXIT_CROSS = NA_EXIT * 8 * 2
# red words (the exit's reduction LDS) of the eight-token combine
EXIT_SS, EXIT_AZ, EXIT_ZZ, EXIT_LOGIT, EXIT_PEAK, EXIT_DEN = 32, 40, 48, 56, 80, 88


def _exit_logit_specs(ahead, t, nb):
    """Token t's nb static logit pairs (kda.ahead_static: pair t * 8 + j)."""
    return [(ahead, t * 8 + j, min(2, nb - j)) for j in range(0, nb, 2)]


def _add_some(x, y):
    return x if y is None else x + y


def _exit_den(e):
    """_store_weights' butterfly (4, 2, 1) over eight lanes; absent sources skipped."""
    ee = list(e) + [None] * (8 - len(e))
    s1 = [_add_some(ee[i], ee[i + 4]) for i in range(4)]
    if len(e) == 1:
        return s1[0]
    return _add_some(s1[0], s1[2]) + _add_some(s1[1], s1[3])


@traced
def exit_loads(c, task):
    """kda.ahead_loads plus the norm weight; and this token's raw static logit
    pairs (issued only, tags included; checked in exit_finish). Every thread
    issues the logit loads (t mod 8) outside the tid < 256 branch: inside it the
    branch-merge vector made LLVM copy the load registers, i.e. wait for these
    uncached loads before the FINAL reduction started."""
    a, nb, tid = c["args"], c["NB"], c["tid"]
    t = tid // 32
    col = task * 128 + tid % 32 * 4
    write = c.get("ar_write", 0)
    bw = c.get("bw", fx.Int32(0))
    ahead = c["ahead"]
    poll = c["poll"]
    raw = poll(_exit_logit_specs(ahead, t % 8, nb), issue=True)
    carry = fx.Vector.filled(2 * (nb + 4), 0, fx.Int32)
    if tid < 256:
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
        wn = raw4(a["in_nw"], col)
        carry = fx.Vector.from_elements(
            [x[k] for x in blocks + [pre, nw, qk, wn] for k in range(2)], fx.Int32
        )
    return carry, raw


@traced
def exit_finish(c, task, loaded, seam=0):
    """The exit seam on premix arithmetic: no MSQ round trip unless the
    squared-norm reconstruction cancels (then premix's explicit fallback)."""
    tid, lane, wave, a, red = c["tid"], c["lane"], c["wave"], c["args"], c["red"]
    nb = c["NB"]
    native = c.get("native_x", False)
    xp = c.get("xpad", 1)
    assert c.get("snapshot") is None and c.get("reset_rt") is None
    assert "bw" not in c and not c.get("tag_x", False)
    assert not c.get("k2_regs", 0) and not c.get("ar_coalesce", False)
    out_eps = c["out_eps"]
    ul = bool(seam & 4)
    eps = c["eps"]
    ahead, poll = c["ahead"], c["poll"]
    part = c["part"]
    cross = shift(part, EXIT_CROSS * 8)
    t, cc = tid // 32, (tid % 32) * 4
    col = task * 128 + cc
    ld, raw = loaded
    vv = fx.Vector.filled(4, 0.0, fx.Float32)
    za = fx.Vector.filled(4, 0.0, fx.Float32)
    if tid < 256:
        got = poll(_exit_logit_specs(ahead, t, nb), initial=raw)
        zl = [f32_of(w) for pair in got for w in pair]
        peak = zl[0]
        for j in range_constexpr(1, nb):
            peak = fx.max(peak, zl[j])
        e = [hw_exp2(zl[j] - peak) for j in range(nb)]
        den = _exit_den(e)
        acc = [fx.Float32(0.0) for _ in range(4)]
        for src in range_constexpr(nb):
            bv = f4(ahead_pair(ld, src))
            acc = [acc[k] + e[src] * bv[k] for k in range(4)]
        pre, w, q = [f4(ahead_pair(ld, j)) for j in range(nb, nb + 3)]
        delta = [fx.ptr_load(c["delta_lds"] + t * 128 + cc + j) for j in range(4)]
        v = [bf16r(pre[j] + delta[j]) for j in range(4)]
        packed = bf4_words(v)
        vv = fx.Vector.from_elements(v, fx.Float32)
        za = fx.Vector.from_elements(acc, fx.Float32)
        bo.buffer_store(packed, rsrc(a["prefix"]), (t * HIDDEN + col) // 2)
        ss = _square(v)
        dt = (
            v[0] * (w[0] * q[0])
            + v[1] * (w[1] * q[1])
            + v[2] * (w[2] * q[2])
            + v[3] * (w[3] * q[3])
        )
        ss = ordered_sum(c, ss, (16, 8, 4, 2, 1))
        dt = ordered_sum(c, dt, (16, 8, 4, 2, 1))
        at = ahead_index(task, t) * 2
        if cc == 0:
            c["put_words"](part, at, [ss.bitcast(fx.Int32), dt.bitcast(fx.Int32)])
        az = acc[0] * v[0] + acc[1] * v[1] + acc[2] * v[2] + acc[3] * v[3]
        az = ordered_sum(c, az, (16, 8, 4, 2, 1))
        zz = ordered_sum(c, _square(acc), (16, 8, 4, 2, 1))
        if cc == 0:
            c["put_words"](cross, at, [az.bitcast(fx.Int32), zz.bitcast(fx.Int32)])
            fx.ptr_store(peak, red + EXIT_PEAK + t)
            fx.ptr_store(den, red + EXIT_DEN + t)
    if wave == 5:
        got5 = poll([(part, 2 * ahead_read(k, lane), 2) for k in range(GSL)], batch=8)
        ss5 = ahead_all(sum_polled(got5), lane)
        dt5 = f32_of(got5[0][1])
        for k in range_constexpr(1, 7):
            dt5 = dt5 + f32_of(got5[k][1])
        logit5 = ahead_logit(ss5, ahead_all(dt5, lane), eps)
        if lane < 8:
            fx.ptr_store(ss5, red + EXIT_SS + lane)
            fx.ptr_store(logit5, red + EXIT_LOGIT + lane)
    if wave == 4:
        got4 = poll([(cross, 2 * ahead_read(k, lane), 2) for k in range(GSL)], batch=8)
        az4 = ahead_all(sum_polled(got4), lane)
        zz4 = f32_of(got4[0][1])
        for h in range_constexpr(1, 7):
            zz4 = zz4 + f32_of(got4[h][1])
        zz4 = ahead_all(zz4, lane)
        if lane < 8:
            fx.ptr_store(az4, red + EXIT_AZ + lane)
            fx.ptr_store(zz4, red + EXIT_ZZ + lane)
    gpu.barrier()
    # premix split=8: every wave combines the eight tokens (lane % 8).
    token = tid // 32 % 8
    at8 = lane % 8
    peak8 = fx.ptr_load(red + EXIT_PEAK + at8)
    den8 = fx.ptr_load(red + EXIT_DEN + at8)
    logit8 = fx.ptr_load(red + EXIT_LOGIT + at8)
    m = fx.max(peak8, logit8)
    x1 = hw_exp2(peak8 - m)
    x2 = hw_exp2(logit8 - m)
    denom = x1 * den8 + x2
    total, ok = _mixed_norm(
        x1,
        x2,
        fx.ptr_load(red + EXIT_SS + at8),
        fx.ptr_load(red + EXIT_AZ + at8),
        fx.ptr_load(red + EXIT_ZZ + at8),
    )
    nr = hw_rsq(total * fx.Float32(1.0 / HIDDEN) + fx.Float32(out_eps) * denom * denom)
    fallback = ok == False  # noqa: E712 - device comparison
    r0 = f32_of(lane_gather(nr.bitcast(fx.Int32), token))
    a0 = f32_of(lane_gather(x1.bitcast(fx.Int32), token))
    b0 = f32_of(lane_gather(x2.bitcast(fx.Int32), token))
    d = f32_of(lane_gather(denom.bitcast(fx.Int32), token))
    y = [za[j] * a0 + vv[j] * b0 for j in range(4)]
    fb = fallback
    if const_expr(ul):
        fb = unlikely(fb)
    if fb:
        y = [y[j] / d for j in range(4)]
        if tid < 256:
            mss = ordered_sum(c, _square(y), (16, 8, 4, 2, 1))
            if cc == 0:
                c["put"](c["msq"], ahead_index(task, t), mss)
        if wave == 6:
            parts = poll([(c["msq"], ahead_read(k, lane), 1) for k in range(GSL)])
            fx.ptr_store(sum_polled(parts), red + MSQ0 + lane)
        gpu.barrier()
        tot = fx.ptr_load(red + MSQ0 + token)
        for g in range_constexpr(1, 8):
            tot = tot + fx.ptr_load(red + MSQ0 + g * 8 + token)
        r0 = hw_rsq(tot * fx.Float32(1.0 / HIDDEN) + fx.Float32(out_eps))
    if tid < 256:
        wn = f4(ahead_pair(ld, nb + 3))
        y = [y[j] * r0 * wn[j] for j in range(4)]
        xw = bf4_words(y)
        at = native_ix(task, t, cc) // 2 if native else (t * HIDDEN + col) // 2
        bo.buffer_store(xw, rsrc(c["xbuf"]), at, cache_modifier=CM_DEV)
    publish(c["put"], c["xrdy"], task * xp, fx.Int32(1), tid == 0)
    gpu.barrier()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 FlyDSL Project Contributors
# Adapted from ROCm/aiter#6173 at 56d6390def (Apache-2.0):
# aiter/ops/flydsl/kernels/glm5_mono/glm/kernel.py
"""The kernel's GEMV, RMSNorm and pair-store helpers, built once in its context.

A traced function of the kernel's context (`kernel.py`): it takes the names it reads
as keyword arguments and returns the helpers the stages call."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from vllm.models.deepseek_v4.amd.mono.common.ops import CM_NT, permlane_swap, traced
from vllm.models.deepseek_v4.amd.mono.common.ops import hw_rsq as _rsq
from vllm.models.deepseek_v4.amd.mono.common.ops import rsrc as _rsrc
from vllm.models.deepseek_v4.amd.mono.common.plan import THREADS, WAVES

from .config import (
    EPS,
    SCALE_BM,
)


class _RowSwapped:
    """A shuffled FP8 weight load's 16 bytes, its halves swapped between lane rows
    2i and 2i + 1 where an element is read: words (lo0, lo1, hi0, hi1)."""

    def __init__(self, raw):
        self.raw = raw

    def __getitem__(self, e):
        lo, hi = permlane_swap(16, self.raw[e % 2], self.raw[e % 2 + 2])
        return lo if e < 2 else hi


@traced
def kernel_units(
    *,
    S,
    bf16_pair,
    block_sums,
    lane,
    lds_ld,
    lds_st,
    mb,
    outs,
    poll,
    red,
    tid,
    v4f,
    wave,
    xs,
    **_,
):
    """The kernel's GEMV units, RMSNorm and pair-store helpers, built once in its context."""
    AT_CM = CM_NT if S != 4 else 0

    def ld_fp8_chunk(w_rsrc, rg, kc, NKC, K, ln, shuffled, cm=0):
        """The 16 bytes lane `ln` holds of 64-k chunk `kc` of row group `rg`:
        packed (`pack_fp8`), or two 8-byte halves of AITER's (16, 16) layout
        ([rows / 16, K / 32, 2, 16 rows, 16 bytes]) in the same order.

        Shuffled: a lane of an even 16-lane row loads the whole 16-byte segment of
        the first K32 block, its partner 16 lanes up the same segment of the second,
        and one 8-byte swap gives each lane its two halves. Partner lanes must load
        the same row group and chunk, and `ln` must keep the lane's row and its
        partner's offset of 16 (`(lane & -16) | f(lane % 16)`). The swap is
        made where the words are first read, so the load stays in flight until then.
        `cm`: the load's cache policy."""
        if const_expr(shuffled):
            b, r = ln // 16, ln % 16
            word = (
                (rg * (K // 32) + 2 * kc) * 512
                + (b // 2) * 256
                + r * 16
                + (b % 2) * 512
            ) // 4
            return _RowSwapped(
                fx.Vector(
                    bo.buffer_load(
                        w_rsrc, word, vec_width=4, dtype=T.i32, cache_modifier=cm
                    )
                )
            )
        return fx.Vector(
            bo.buffer_load(
                w_rsrc,
                ((rg * NKC + kc) * 64 + ln) * 4,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=cm,
            )
        )

    def fp8_scaled_bf16x8(word0, word1, scale):
        """Eight E4M3 values times a power-of-two f32 scale, as bf16 (exact)."""
        parts = []
        for word in (word0, word1):
            for half in range_constexpr(2):
                pair = fx.Vector(
                    rocdl.cvt_scalef32_pk_bf16_fp8(
                        T.vec(2, T.bf16),
                        as_ir_value(word),
                        as_ir_value(scale),
                        bool(half),
                    )
                )
                parts += [pair[0], pair[1]]
        return fx.Vector.from_elements(parts, fx.BFloat16)

    def unit_mx(w_rsrc, s_rsrc, rg, kc, K, b_word, shuffled, cm=0):
        """Issue 128 k (64-k chunks kc, kc + 1; kc even) of row group `rg` of an
        MXFP8 matrix with row-major E8M0 [N, K / 32]: a lane's row has four scales
        in one dword. Row-major values load as the shuffled ones do: 16 bytes of one
        32-k block a lane, halves swapped with the lane 16 away."""
        b, row = lane // 16, rg * 16 + lane % 16
        if const_expr(shuffled):
            wv = [
                ld_fp8_chunk(w_rsrc, rg, kc + h, 0, K, lane, True, cm) for h in range(2)
            ]
        else:
            wv = [
                _RowSwapped(
                    fx.Vector(
                        bo.buffer_load(
                            w_rsrc,
                            (row * K + (kc + h) * 64 + (b % 2) * 32 + (b // 2) * 16)
                            // 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=cm,
                        )
                    )
                )
                for h in range(2)
            ]
        codes = fx.Int32(
            bo.buffer_load(s_rsrc, row * (K // 128) + kc // 2, vec_width=1, dtype=T.i32)
        )
        return ("fp8mx2", (wv, codes), None, b_word + b * 4)

    def unit_fp8x2(
        w_rsrc,
        s_rsrc,
        rg,
        kc,
        NKC,
        K,
        b_word,
        coef=None,
        scale_rows=SCALE_BM,
        shuffled=False,
        cm=0,
    ):
        """Issue both 64-k halves of one 128-k FP8 weight-scale block."""
        return unit_mx(w_rsrc, s_rsrc, rg, kc, K, b_word, shuffled, cm)

    def unit_bf16(w_rsrc, rg, kc, NKC, b_word, ln=None):
        ln = lane if ln is None else ln
        wv = [
            fx.Vector(
                bo.buffer_load(
                    w_rsrc,
                    (((rg * NKC + kc) * 2 + sp) * 64 + ln) * 4,
                    vec_width=4,
                    dtype=T.i32,
                )
            )
            for sp in range(2)
        ]
        return ("bf16", wv, None, b_word + (lane // 16) * 4)

    def unit_attention(
        w_rsrc,
        s_rsrc,
        rg,
        kc,
        NKC,
        K,
        BK,
        b_word,
        ln=None,
        scale_rows=SCALE_BM,
        coef=None,
        shuffled=False,
        cm=0,
    ):
        if const_expr(BK == 64):  # W_UK
            return unit_bf16(w_rsrc, rg, kc, NKC, b_word, ln)
        return unit_fp8x2(
            w_rsrc,
            s_rsrc,
            rg,
            kc,
            NKC,
            K,
            b_word,
            scale_rows=scale_rows,
            shuffled=shuffled,
            cm=cm,
        )

    def mma_units(acc, units):
        """acc[4] += coef * (W_chunk @ X_chunk) for every issued unit."""
        for fmt, wv, coef, bw in units:
            c = fx.Vector.filled(4, 0.0, fx.Float32)
            if const_expr(fmt == "fp8mx2"):
                halves, codes = wv
                for sp in range_constexpr(4):
                    ws = (sp % 2) * 2
                    code = codes.shrui(fx.Int32(sp * 8)) & fx.Int32(0xFF)
                    a = fp8_scaled_bf16x8(
                        halves[sp // 2][ws],
                        halves[sp // 2][ws + 1],
                        (code << fx.Int32(23)).bitcast(fx.Float32),
                    )
                    b = fx.ptr_load(xs + (bw + sp * 16), result_type=v4f).bitcast(
                        fx.BFloat16
                    )
                    c = fx.Vector(
                        rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a, b, c])
                    )
            nsp = (
                4
                if fmt == "fp8x2"
                else (
                    2
                    if fmt
                    not in (
                        "f8f8",
                        "fp8mx2",
                        "ptpc",
                        "ptpc64",
                        "mxfp4",
                        "mxfp4_bf16",
                        "native_mxfp4",
                        "fp4",
                    )
                    else 0
                )
            )
            for sp in range_constexpr(nsp):
                a = wv[sp].bitcast(fx.BFloat16)
                b = fx.ptr_load(xs + (bw + sp * 16), result_type=v4f).bitcast(
                    fx.BFloat16
                )
                c = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a, b, c]))
            if const_expr(coef is None):
                acc = [acc[e] + c[e] for e in range(4)]
        return acc

    def run_units(make_unit, cpw, batch, pre=None):
        """Software pipelined: issue batch b+1's loads before computing batch b.
        `pre` = the already-issued first batch (prefetched before a wait)."""
        acc = [fx.Float32(0.0) for _ in range(4)]
        starts = list(range(0, cpw, batch))
        cur = (
            pre
            if pre is not None
            else [make_unit(c) for c in range(0, min(batch, cpw))]
        )
        for bi in range_constexpr(len(starts)):
            nxt = None
            if const_expr(bi + 1 < len(starts)):
                n0 = starts[bi + 1]
                nxt = [make_unit(c) for c in range(n0, min(n0 + batch, cpw))]
            acc = mma_units(acc, cur)
            cur = nxt
        return acc

    def reduce_rows(R, acc, emit, count=S):
        """Sum per-wave MFMA tiles; emit(row_local, local sample column, value)."""
        wpr = WAVES // R
        fx.ptr_store(
            fx.Vector.from_elements(acc, fx.Float32), red + (wave * 64 + lane) * 4
        )
        gpu.barrier()
        n_out = R * 16 * count
        for i in range_constexpr((n_out + THREADS - 1) // THREADS):
            t = tid + i * THREADS
            if t < n_out:
                rl = t % (R * 16)
                n = t // (R * 16)
                r = rl % 16
                tot = fx.Float32(0.0)
                for j in range_constexpr(wpr):
                    ww = (rl // 16) * wpr + j
                    tot = tot + lds_ld(red, (ww * 64 + n + 16 * (r // 4)) * 4 + r % 4)
                emit(rl, n, tot)

    def emit_out(stride):
        def f(rl, n, v):
            lds_st(outs, n * stride + rl, v)

        return f

    def attention_b_word(element):
        return element // 2

    def stage_x_rmsnorm(ld4s, n, gamma, mark=None, loaded=None, count=S, first=0):
        """LDS bf16 X[first + s][0:n] = bf16(rmsnorm(x_s) * gamma) for every sample s,
        where ld4s([(s, k)]) -> [(x_s[k], .., x_s[k+3])] (one batched load); returns the
        rstds. `loaded`: the (gamma, x) loads already issued by load_x_rmsnorm."""
        per = n // (4 * THREADS)
        ks = [(tid + i * THREADS) * 4 for i in range(per)]
        gs, vals = (
            loaded if loaded is not None else load_x_rmsnorm(ld4s, n, gamma, count)
        )
        sss = []
        for s in range_constexpr(count):
            ss = fx.Float32(0.0)
            for i in range_constexpr(per):
                for a in vals[s * per + i]:
                    ss = ss + a * a
            sss.append(ss)
        rstds = [_rsq(tot * (1.0 / n) + EPS) for tot in block_sums(sss)]
        for s in range_constexpr(count):
            for i in range_constexpr(per):
                a = vals[s * per + i]
                for j in range_constexpr(2):
                    lds_st(
                        xs,
                        ((first + s) * n + ks[i]) // 2 + j,
                        bf16_pair(
                            a[2 * j] * rstds[s] * gs[i][2 * j],
                            a[2 * j + 1] * rstds[s] * gs[i][2 * j + 1],
                        ),
                    )
        return rstds

    def load_x_rmsnorm(ld4s, n, gamma, count=S):
        """The gamma loads (issued ahead of the wait), then ld4s -> (gammas, x values)."""
        rg_ = _rsrc(gamma)
        ks = [(tid + i * THREADS) * 4 for i in range(n // (4 * THREADS))]
        gs = []
        for k in ks:
            g = (
                fx.Vector(bo.buffer_load(rg_, k // 2, vec_width=2, dtype=T.i32))
                .bitcast(fx.BFloat16)
                .to(fx.Float32)
            )
            gs.append([g[j] for j in range(4)])
        return gs, ld4s([(s, k) for s in range(count) for k in ks])

    def stage_x_pairs(name, n_total, src_of):
        """LDS bf16 X[k] = packed bf16 mailbox `name` element src_of(k) for k < n_total
        (src_of contiguous over aligned groups of 4): one 16-byte poll per 4 elements.
        """
        nq = n_total // 4
        full = nq // THREADS
        vals = poll(
            [(mb(name), src_of((tid + i * THREADS) * 4) // 2, 2) for i in range(full)]
        )
        for i in range_constexpr(full):
            for j in range_constexpr(2):
                lds_st(xs, (tid + i * THREADS) * 2 + j, vals[i][j].bitcast(fx.Float32))
        if const_expr(nq % THREADS):
            w = tid + full * THREADS
            if w < nq:
                v = poll([(mb(name), src_of(w * 4) // 2, 2)])[0]
                for j in range_constexpr(2):
                    lds_st(xs, w * 2 + j, v[j].bitcast(fx.Float32))

    return (
        AT_CM,
        attention_b_word,
        emit_out,
        load_x_rmsnorm,
        mma_units,
        reduce_rows,
        run_units,
        stage_x_pairs,
        stage_x_rmsnorm,
        unit_attention,
        unit_bf16,
        unit_fp8x2,
    )

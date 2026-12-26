# Derived from FlashInfer 0.7.4 flashinfer/gemm/kernels/dense_blockscaled_gemm_sm100.py. Modified by NVIDIA: the epilogue applies the Kimi K3 KDA causal conv1d + SiLU to the q|k|v columns and stores them as dense planes, with a row-group raster.
# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# This file is ported from TensorRT-LLM's dense_blockscaled_gemm_persistent.py
# with modifications for FlashInfer integration.
# Original: https://github.com/NVIDIA/TensorRT-LLM

from typing import Optional, Tuple, Type, Union

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass.cute.nvgpu import cpasync, tcgen05

from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100_common import _Sm100BlockScaledGemmCommon




# ---- schedule helpers ----
from cutlass import Int32 as _I32, Int64 as _I64  # noqa: E402


def _k3_asm(code, cons, args, rtype, effects=True, loc=None, ip=None):
    vals = []
    for v in args:
        if hasattr(v, "toint"):
            v = v.toint(loc=loc, ip=ip)
        vals.append(v.ir_value(loc=loc, ip=ip))
    if rtype is None:
        llvm.inline_asm(None, vals, code, cons, has_side_effects=True, is_align_stack=False,
                        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
        return None
    out = llvm.inline_asm(rtype.mlir_type, vals, code, cons, has_side_effects=effects, is_align_stack=False,
                          asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return rtype(out)


def k3_remap(tc, params, g, cl):
    """k3_grp: N-major raster inside M groups of g clusters with a SHORTER LAST GROUP (no padded M work).
    tc = the tile coord the swizzle-1 (M-fastest) scheduler produced; returns the regrouped tile coord.
    Branch-free (both arms computed, blended) so it traces inside any warp-role loop."""
    mc = cute.size(params.problem_layout_ncluster_mnl, mode=[0])
    nc = cute.size(params.problem_layout_ncluster_mnl, mode=[1])
    mcl = tc[0] // cl[0]
    cm = tc[0] - mcl * cl[0]
    ncl = tc[1] // cl[1]
    cn = tc[1] - ncl * cl[1]
    w = mcl + mc * ncl
    full = mc // g
    fu = full * g * nc
    grp = w // (g * nc)
    r = w - grp * (g * nc)
    m_a = grp * g + r % g
    n_a = r // g
    rem = cutlass.max(mc - full * g, 1)
    w2 = cutlass.max(w - fu, 0)
    m_b = full * g + w2 % rem
    n_b = w2 // rem
    f = _I32(w < fu)
    m2 = f * m_a + (1 - f) * m_b
    n2 = f * n_a + (1 - f) * n_b
    return (m2 * cl[0] + cm, n2 * cl[1] + cn, tc[2])


@dsl_user_op
def k3_stamp(base, cta, tile, slot, *, loc=None, ip=None):
    """st.global.u64 [base + ((cta * 128 + min(tile, 127)) * 8 + slot) * 8] = %globaltimer"""
    t = _k3_asm("mov.u64 $0, %globaltimer;", "=l", (), _I64, True, loc, ip)
    off = ((_I64(cta) * _I64(128) + _I64(tile)) * _I64(8) + _I64(slot)) * _I64(8)
    _k3_asm("st.global.u64 [$0], $1;", "l,l", (_I64(base) + off, t), None, True, loc, ip)


# ---- KDA causal conv in the epilogue (see the k31_r2 docstring) ----
from cutlass import Float32 as _F32, Int32 as _I32, Int64 as _I64, Uint32 as _U32  # noqa: E402


def _k31_asm(code, cons, args, rtypes, effects=False, loc=None, ip=None):
    vals = []
    for v in args:
        if hasattr(v, "toint"):
            v = v.toint(loc=loc, ip=ip)
        vals.append(v.ir_value(loc=loc, ip=ip))
    if rtypes is None:
        llvm.inline_asm(None, vals, code, cons, has_side_effects=True, is_align_stack=False,
                        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
        return None
    if isinstance(rtypes, tuple):
        ty = llvm.StructType.get_literal([d.mlir_type for d in rtypes])
        out = llvm.inline_asm(ty, vals, code, cons, has_side_effects=effects, is_align_stack=False,
                              asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
        return tuple(d(llvm.extractvalue(d.mlir_type, out, [i], loc=loc, ip=ip)) for i, d in enumerate(rtypes))
    out = llvm.inline_asm(rtypes.mlir_type, vals, code, cons, has_side_effects=effects, is_align_stack=False,
                          asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return rtypes(out)


@dsl_user_op
def k31_bf16r(x, *, loc=None, ip=None):
    return _k31_asm("{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; cvt.f32.bf16 $0, h; }", "=f,f", (_F32(x),), _F32,
                    False, loc, ip)


_K31_TAPS = (
    "{ .reg .f32 x1, x2, x3, a, t, e, d; .reg .pred p1, p2, p3; "
    "shfl.sync.up.b32 x1, $1, 1, 0, 0xffffffff; shfl.sync.up.b32 x2, $1, 2, 0, 0xffffffff; "
    "shfl.sync.up.b32 x3, $1, 3, 0, 0xffffffff; "
    "setp.lt.u32 p1, $5, 1; setp.lt.u32 p2, $5, 2; setp.lt.u32 p3, $5, 3; "
    "@p1 mov.f32 x1, $2; @p2 mov.f32 x2, $3; @p3 mov.f32 x3, $4; "
    "fma.rn.f32 a, x3, $6, 0f00000000; fma.rn.f32 a, x2, $7, a; fma.rn.f32 a, x1, $8, a; fma.rn.f32 a, $1, $9, a; "
    "mul.f32 t, a, 0fBFB8AA3B; ex2.approx.f32 e, t; add.f32 d, e, 0f3F800000; div.full.f32 a, a, d; "
    "setp.ne.u32 p1, $10, 0; selp.f32 $0, $1, a, p1; }"
)


@dsl_user_op
def k31_conv_taps(x, h1, h2, h3, lane, w0, w1, w2, w3, keep_raw, *, loc=None, ip=None):
    """SiLU(FIR) of row t from x (row t) and the shuffled rows t-1..t-3 (lanes < d take h_d); keep_raw != 0 -> x."""
    return _k31_asm(_K31_TAPS, "=f,f,f,f,f,r,f,f,f,f,r",
                    (_F32(x), _F32(h1), _F32(h2), _F32(h3), _U32(lane), _F32(w0), _F32(w1), _F32(w2), _F32(w3),
                     _U32(keep_raw)), _F32, True, loc, ip)


def _k31_taps2_code(off):
    return (
        "{ .reg .f32 x1, x2, x3, h1, h2, h3, a, t, e, d; .reg .pred p1, p2, p3, pk; "
        "setp.lt.u32 p1, $2, 1; setp.lt.u32 p2, $2, 2; setp.lt.u32 p3, $2, 3; "
        f"@p1 ld.shared.f32 h1, [$3+{off}]; @p2 ld.shared.f32 h2, [$4+{off}]; @p3 ld.shared.f32 h3, [$5+{off}]; "
        "shfl.sync.up.b32 x1, $1, 1, 0, 0xffffffff; shfl.sync.up.b32 x2, $1, 2, 0, 0xffffffff; "
        "shfl.sync.up.b32 x3, $1, 3, 0, 0xffffffff; "
        "@p1 mov.f32 x1, h1; @p2 mov.f32 x2, h2; @p3 mov.f32 x3, h3; "
        "fma.rn.f32 a, x3, $6, 0f00000000; fma.rn.f32 a, x2, $7, a; fma.rn.f32 a, x1, $8, a; fma.rn.f32 a, $1, $9, a; "
        "mul.f32 t, a, 0fBFB8AA3B; ex2.approx.f32 e, t; add.f32 d, e, 0f3F800000; div.full.f32 a, a, d; "
        "setp.ne.u32 pk, $10, 0; selp.f32 $0, $1, a, pk; }"
    )


@dsl_user_op
def k31_conv_taps2(x, lane, a1, a2, a3, w0, w1, w2, w3, keep_raw, off: int, *, loc=None, ip=None):
    """As k31_conv_taps, with the halo rows read inside (lanes < d: ld.shared [a_d + off], predicated, no branch)."""
    return _k31_asm(_k31_taps2_code(off), "=f,f,r,r,r,r,f,f,f,f,r",
                    (_F32(x), _U32(lane), _U32(a1), _U32(a2), _U32(a3), _F32(w0), _F32(w1), _F32(w2), _F32(w3),
                     _U32(keep_raw)), _F32, True, loc, ip)


@dsl_user_op
def k31_ld4f(ptr, *, loc=None, ip=None):
    return _k31_asm("ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", (ptr,), (_F32,) * 4, False,
                    loc, ip)


@dsl_user_op
def k31_pack2(xa, xb, *, loc=None, ip=None):
    """bf16x2 of two FP32 accumulators (low half = xa): the C store's RN rounding, packed."""
    return _k31_asm("cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", (_F32(xa), _F32(xb)), _U32, False, loc, ip)


@dsl_user_op
def k31_sts32_hi(addr, v, lane, *, loc=None, ip=None):
    """st.shared.b32 [addr], v on lanes 29-31 only (predicated; no branch)."""
    _k31_asm("{ .reg .pred p; setp.ge.u32 p, $2, 29; @p st.shared.b32 [$0], $1; }", "r,r,r,~{memory}",
             (_U32(addr), _U32(v), _U32(lane)), None, True, loc, ip)


@dsl_user_op
def k31_stg_v4_if(ptr, a, b, c, d, pred, *, loc=None, ip=None):
    _k31_asm("{ .reg .pred p; setp.ne.u32 p, $5, 0; @p st.global.v4.b32 [$0], {$1, $2, $3, $4}; }",
             "l,r,r,r,r,r,~{memory}", (ptr, _U32(a), _U32(b), _U32(c), _U32(d), _U32(pred)), None, True, loc, ip)


@dsl_user_op
def k31_ld4b(ptr, *, loc=None, ip=None):
    return _k31_asm("ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", (ptr,), (_U32,) * 4, False,
                    loc, ip)


def _k31_pair_code(off):
    """Two columns of one row from a bf16x2 word: taps by shfl.sync.up of the packed word (lanes < d take the halo
    word at [a_d + off]); f32x2 FIR (per-lane fma.rn = the stock fma.rn.f32x2) and SiLU (per-lane ex2 / div.full)."""
    return (
        "{ .reg .b32 p1, p2, p3, h1, h2, h3, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, kz, knl, kone, ta, tb, ea, eb, "
        "da, db, ra, rb; .reg .b64 X0, X1, X2, X3, W0, W1, W2, W3, A, T, E, D, Z, NL, ONE; "
        ".reg .pred q1, q2, q3, pk; "
        "setp.lt.u32 q1, $3, 1; setp.lt.u32 q2, $3, 2; setp.lt.u32 q3, $3, 3; "
        f"@q1 ld.shared.b32 h1, [$4+{off}]; @q2 ld.shared.b32 h2, [$5+{off}]; @q3 ld.shared.b32 h3, [$6+{off}]; "
        "shfl.sync.up.b32 p1, $2, 1, 0, 0xffffffff; shfl.sync.up.b32 p2, $2, 2, 0, 0xffffffff; "
        "shfl.sync.up.b32 p3, $2, 3, 0, 0xffffffff; "
        "@q1 mov.b32 p1, h1; @q2 mov.b32 p2, h2; @q3 mov.b32 p3, h3; "
        "shl.b32 x0a, $2, 16; and.b32 x0b, $2, 0xFFFF0000; shl.b32 x1a, p1, 16; and.b32 x1b, p1, 0xFFFF0000; "
        "shl.b32 x2a, p2, 16; and.b32 x2b, p2, 0xFFFF0000; shl.b32 x3a, p3, 16; and.b32 x3b, p3, 0xFFFF0000; "
        "mov.b64 X0, {x0a, x0b}; mov.b64 X1, {x1a, x1b}; mov.b64 X2, {x2a, x2b}; mov.b64 X3, {x3a, x3b}; "
        "mov.b64 W0, {$7, $8}; mov.b64 W1, {$9, $10}; mov.b64 W2, {$11, $12}; mov.b64 W3, {$13, $14}; "
        "mov.b32 kz, 0; mov.b64 Z, {kz, kz}; "
        "fma.rn.f32x2 A, X3, W0, Z; fma.rn.f32x2 A, X2, W1, A; fma.rn.f32x2 A, X1, W2, A; fma.rn.f32x2 A, X0, W3, A; "
        "mov.b32 knl, 0fBFB8AA3B; mov.b64 NL, {knl, knl}; mul.f32x2 T, A, NL; mov.b64 {ta, tb}, T; "
        "ex2.approx.f32 ea, ta; ex2.approx.f32 eb, tb; mov.b64 E, {ea, eb}; "
        "mov.b32 kone, 0f3F800000; mov.b64 ONE, {kone, kone}; add.f32x2 D, E, ONE; mov.b64 {da, db}, D; "
        "mov.b64 {ra, rb}, A; div.full.f32 ra, ra, da; div.full.f32 rb, rb, db; "
        "setp.ne.u32 pk, $15, 0; selp.b32 $0, x0a, ra, pk; selp.b32 $1, x0b, rb, pk; }"
    )


@dsl_user_op
def k31_conv_pair(pkw, lane, a1, a2, a3, w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b, keep_raw, off: int, *, loc=None,
                  ip=None):
    return _k31_asm(_k31_pair_code(off), "=f,=f,r,r,r,r,r,r,r,r,r,r,r,r,r,r",
                    (_U32(pkw), _U32(lane), _U32(a1), _U32(a2), _U32(a3), _U32(w0a), _U32(w0b), _U32(w1a),
                     _U32(w1b), _U32(w2a), _U32(w2b), _U32(w3a), _U32(w3b), _U32(keep_raw)), (_F32, _F32), True,
                    loc, ip)


def _k31_pair4_code():
    """As _k31_pair_code with the three halo words as inputs ($4-$6), no memory access (pure)."""
    return (
        "{ .reg .b32 p1, p2, p3, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, kz, knl, kone, ta, tb, ea, eb, "
        "da, db, ra, rb; .reg .b64 X0, X1, X2, X3, W0, W1, W2, W3, A, T, E, D, Z, NL, ONE; "
        ".reg .pred q1, q2, q3, pk; "
        "setp.lt.u32 q1, $3, 1; setp.lt.u32 q2, $3, 2; setp.lt.u32 q3, $3, 3; "
        "shfl.sync.up.b32 p1, $2, 1, 0, 0xffffffff; shfl.sync.up.b32 p2, $2, 2, 0, 0xffffffff; "
        "shfl.sync.up.b32 p3, $2, 3, 0, 0xffffffff; "
        "@q1 mov.b32 p1, $4; @q2 mov.b32 p2, $5; @q3 mov.b32 p3, $6; "
        "shl.b32 x0a, $2, 16; and.b32 x0b, $2, 0xFFFF0000; shl.b32 x1a, p1, 16; and.b32 x1b, p1, 0xFFFF0000; "
        "shl.b32 x2a, p2, 16; and.b32 x2b, p2, 0xFFFF0000; shl.b32 x3a, p3, 16; and.b32 x3b, p3, 0xFFFF0000; "
        "mov.b64 X0, {x0a, x0b}; mov.b64 X1, {x1a, x1b}; mov.b64 X2, {x2a, x2b}; mov.b64 X3, {x3a, x3b}; "
        "mov.b64 W0, {$7, $8}; mov.b64 W1, {$9, $10}; mov.b64 W2, {$11, $12}; mov.b64 W3, {$13, $14}; "
        "mov.b32 kz, 0; mov.b64 Z, {kz, kz}; "
        "fma.rn.f32x2 A, X3, W0, Z; fma.rn.f32x2 A, X2, W1, A; fma.rn.f32x2 A, X1, W2, A; fma.rn.f32x2 A, X0, W3, A; "
        "mov.b32 knl, 0fBFB8AA3B; mov.b64 NL, {knl, knl}; mul.f32x2 T, A, NL; mov.b64 {ta, tb}, T; "
        "ex2.approx.f32 ea, ta; ex2.approx.f32 eb, tb; mov.b64 E, {ea, eb}; "
        "mov.b32 kone, 0f3F800000; mov.b64 ONE, {kone, kone}; add.f32x2 D, E, ONE; mov.b64 {da, db}, D; "
        "mov.b64 {ra, rb}, A; div.full.f32 ra, ra, da; div.full.f32 rb, rb, db; "
        "setp.ne.u32 pk, $15, 0; selp.b32 $0, x0a, ra, pk; selp.b32 $1, x0b, rb, pk; }"
    )


@dsl_user_op
def k31_conv_pair4(pkw, lane, h1, h2, h3, w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b, keep_raw, *, loc=None, ip=None):
    return _k31_asm(_k31_pair4_code(), "=f,=f,r,r,r,r,r,r,r,r,r,r,r,r,r,r",
                    (_U32(pkw), _U32(lane), _U32(h1), _U32(h2), _U32(h3), _U32(w0a), _U32(w0b), _U32(w1a),
                     _U32(w1b), _U32(w2a), _U32(w2b), _U32(w3a), _U32(w3b), _U32(keep_raw)), (_F32, _F32), False,
                    loc, ip)


@dsl_user_op
def k31_lds128_lo3(addr, lane, *, loc=None, ip=None):
    """ld.shared.v4.b32 on lanes 0-2 only (predicated, zeros elsewhere); a side-effecting load (stays after the barrier)."""
    return _k31_asm("{ .reg .pred p; setp.lt.u32 p, $5, 3; mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; "
                    "mov.b32 $3, 0; @p ld.shared.v4.b32 {$0, $1, $2, $3}, [$4]; }", "=r,=r,=r,=r,r,r",
                    (_U32(addr), _U32(lane)), (_U32,) * 4, True, loc, ip)


def _k31_conv_subtile_pairs4(acc, n, lane, wp, hbase, wpi, c0, keep, save, sp, bar_id, bar_threads):
    """v4: as v3, but the halo words of 4 pairs come by one predicated LDS.128 per tap row, and the pair math is a
    pure asm (its weight loads can be hoisted and pipelined)."""
    import cutlass.cute as _cute
    pks = [k31_pack2(acc[2 * j], acc[2 * j + 1]) for j in range(n // 2)]
    hrow = hbase + (wp * 3 + cutlass.max(lane, 29) - 29) * 64
    for j in range(n // 2):
        k31_sts32_hi(hrow + j * 4, pks[j], lane)
    for q in range(n // 8):
        k31_stg_v4_if(sp + _I64(8 * q), pks[4 * q], pks[4 * q + 1], pks[4 * q + 2], pks[4 * q + 3], save)
    ws = []
    for j in range(n // 2):
        ws.append((k31_ld4b(wpi + _I64((c0 // 2 + j) * 8)), k31_ld4b(wpi + _I64((c0 // 2 + j) * 8 + 4))))
    _cute.arch.barrier(barrier_id=bar_id, number_of_threads=bar_threads)
    hb = cutlass.max(wp - 1, 0) * 3
    a1 = hbase + (hb + cutlass.min(lane + 2, 2)) * 64
    a2 = hbase + (hb + cutlass.min(lane + 1, 2)) * 64
    a3 = hbase + (hb + cutlass.min(lane, 2)) * 64
    for q in range(n // 8):
        h1v = k31_lds128_lo3(a1 + 16 * q, lane)
        h2v = k31_lds128_lo3(a2 + 16 * q, lane)
        h3v = k31_lds128_lo3(a3 + 16 * q, lane)
        for u in range(4):
            j = 4 * q + u
            w01, w23 = ws[j]
            ya, yb = k31_conv_pair4(pks[j], lane, h1v[u], h2v[u], h3v[u], w01[0], w01[1], w01[2], w01[3], w23[0],
                                    w23[1], w23[2], w23[3], keep)
            acc[2 * j] = ya
            acc[2 * j + 1] = yb


def _k31_conv_subtile_pairs(acc, n, lane, wp, hbase, wpi, c0, keep, save, sp, bar_id, bar_threads):
    """Trace-time body of the v3 (packed-pair) epilogue conv for one 32-column subtile."""
    import cutlass.cute as _cute
    pks = [k31_pack2(acc[2 * j], acc[2 * j + 1]) for j in range(n // 2)]
    hrow = hbase + (wp * 3 + cutlass.max(lane, 29) - 29) * 64   # this warp's rows 29-31 -> halo [warp][row - 29][pair]
    for j in range(n // 2):
        k31_sts32_hi(hrow + j * 4, pks[j], lane)
    for q in range(n // 8):
        k31_stg_v4_if(sp + _I64(8 * q), pks[4 * q], pks[4 * q + 1], pks[4 * q + 2], pks[4 * q + 3], save)
    _cute.arch.barrier(barrier_id=bar_id, number_of_threads=bar_threads)
    hb = cutlass.max(wp - 1, 0) * 3
    a1 = hbase + (hb + cutlass.min(lane + 2, 2)) * 64
    a2 = hbase + (hb + cutlass.min(lane + 1, 2)) * 64
    a3 = hbase + (hb + cutlass.min(lane, 2)) * 64
    for j in range(n // 2):
        w01 = k31_ld4b(wpi + _I64((c0 // 2 + j) * 8))
        w23 = k31_ld4b(wpi + _I64((c0 // 2 + j) * 8 + 4))
        ya, yb = k31_conv_pair(pks[j], lane, a1, a2, a3, w01[0], w01[1], w01[2], w01[3], w23[0], w23[1], w23[2],
                               w23[3], keep, 4 * j)
        acc[2 * j] = ya
        acc[2 * j + 1] = yb


def _k31_load_ws(wptr, c0, b):
    """Trace-time helper: the 8 columns' FP32 taps [4] of a batch (independent pure loads, issued together)."""
    return [k31_ld4f(wptr + _I64((c0 + b + j) * 4)) for j in range(8)]


@dsl_user_op
def k31_ldu8(ptr, *, loc=None, ip=None):
    return _k31_asm("{ .reg .b16 b; ld.global.nc.u8 b, [$1]; cvt.u32.u16 $0, b; }", "=r,l", (ptr,), _U32, False,
                    loc, ip)


@dsl_user_op
def k31_st_bf16x2_if(ptr, a, b, pred, *, loc=None, ip=None):
    _k31_asm("{ .reg .b32 r; .reg .pred p; setp.ne.u32 p, $3, 0; cvt.rn.bf16x2.f32 r, $2, $1; @p st.global.b32 [$0], r; }",
             "l,f,f,r,~{memory}", (ptr, _F32(a), _F32(b), _U32(pred)), None, True, loc, ip)



def _per_token_fragment_plan(shape, stride, token_axis):
    """Static analysis of a t2r fragment of the identity tensor over C.

    ``shape``/``stride`` are the (hierarchical, static) layout of the
    per-thread fragment; strides are ``ScaledBasis`` values ``k@axis`` or 0.
    Returns ``(offsets, distinct)``: for every fragment element (in the
    colexicographic order the fragment is indexed with) its token-axis
    offset relative to element 0, and the sorted distinct offsets. Returns
    ``None`` when the layout is not fully static, so the caller falls back
    to one load per element.
    """
    leaves = []

    def walk(sh, st):
        if isinstance(sh, (tuple, list)):
            if not isinstance(st, (tuple, list)) or len(sh) != len(st):
                return False
            return all(walk(a, b) for a, b in zip(sh, st, strict=True))
        if not isinstance(sh, int):
            return False
        mode = getattr(st, "mode", None)
        value = getattr(st, "value", st)
        if mode is None:
            if not isinstance(value, int) or value != 0:
                return sh == 1 or value == 0
            leaves.append((sh, 0))
            return True
        if not isinstance(value, int):
            return False
        leaves.append((sh, value if list(mode)[0] == token_axis else 0))
        return True

    if not walk(shape, stride):
        return None
    offsets = []
    total = 1
    for extent, _ in leaves:
        total *= extent
    for i in range(total):
        rem = i
        off = 0
        for extent, scale in leaves:
            off += (rem % extent) * scale
            rem //= extent
        offsets.append(off)
    return offsets, sorted(set(offsets))


from cutlass.cute.arch import griddepcontrol_launch_dependents, griddepcontrol_wait
from cutlass.pipeline import PipelineTmaUmma, PipelineUmmaAsync


@dsl_user_op
def _l2_cache_policy(evict: str, *, loc=None, ip=None) -> cutlass.Int64:
    """Runtime ``createpolicy`` L2 eviction policy (fraction 1.0) for TMA loads.

    ``evict`` is ``"evict_first"`` (stream-once operand) or ``"evict_last"``
    (operand re-read by every CTA). Kept a runtime instruction on purpose: a
    constant policy makes ptxas emit an invalid encoding on some toolchains.
    """
    return cutlass.Int64(
        llvm.inline_asm(
            cutlass.Int64.mlir_type,
            [],
            f"createpolicy.fractional.L2::{evict}.b64 $0, 1.0;",
            "=l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


class K31R2Kernel(_Sm100BlockScaledGemmCommon):
    """Implements batched matrix multiplication (C = A x SFA x B x SFB) with support for various data types
    and Blackwell GPU architectural features, including persistent tile scheduling and warp specialization.

    Notes:
        - In the current version, tensors A and B must have the same data type.
          For example, using Float8E4M3FN for A and Float8E5M2 for B is not supported.
        - Supported combinations of A/B data types, scale factor (SF) data types, and SF vector size:
            * MXF8:   A/B: Float8E5M2/Float8E4M3FN, SF: Float8E8M0FNU, sf_vec_size: 32
            * MXF4:   A/B: Float4E2M1FN,            SF: Float8E8M0FNU, sf_vec_size: 32
            * NVF4:   A/B: Float4E2M1FN,            SF: Float8E8M0FNU/Float8E4M3FN, sf_vec_size: 16
        - Supported accumulator data types:
            * Float32
        - Supported C data types:
            * Float32
            * Float16/BFloat16
            * Float8E4M3FN/Float8E5M2
        - Constraints:
            * MMA tiler M must be 128 or 256 (use_2cta_instrs).
            * MMA tiler N must be 64/128/192/256
            * Cluster shape M must be a multiple of 2 if MMA tiler M is 256.
            * Cluster shape M/N must be positive and a power of 2, with total cluster size <= 16.
            * Cluster shape M/N must be <= 4 for scale factor multicasts due to limited scale factor size.

    Example:
        >>> gemm = Sm100BlockScaledPersistentDenseGemmKernel(
        ...     sf_vec_size=16,
        ...     mma_tiler_mn=(256, 128),
        ...     cluster_shape_mn=(2, 1)
        ... )
        >>> gemm(a_tensor, b_tensor, sfa_tensor, sfb_tensor, c_tensor, max_active_clusters, stream)
    """

    # Largest kernel N a narrow (< 64) N tile may run at. A narrow tile is a
    # sub-tile of the 128-token SFB tile: the mainloop shifts the MMA's SFB
    # TMEM column by tok_off // 32, and an odd shift makes tcgen05.mma fault,
    # so every sub-tile must stay within the first 32 tokens. See can_implement.
    NARROW_TILE_MAX_N = 32

    @classmethod
    def narrow_tile_ok(cls, tile_n: int, kernel_n: int) -> bool:
        """Whether an MMA N tile of width ``tile_n`` may run at ``kernel_n``.

        Tiles of 64 or wider are unrestricted; narrow tiles must stay within
        ``NARROW_TILE_MAX_N`` kernel-N columns (kernel N is the token count
        under swap_ab). Shared by can_implement and by the mm_mxfp8 / mm_fp4
        runners, which re-check a tactic before launching it.
        """
        return tile_n >= 64 or kernel_n <= cls.NARROW_TILE_MAX_N

    def __init__(
        self,
        sf_vec_size: int,
        mma_tiler_mn: Tuple[int, int],
        cluster_shape_mn: Tuple[int, int],
        use_prefetch: bool = False,
        enable_pdl: bool = True,
        per_token_alpha: Optional[str] = None,
        mma_inst_tile_k: int = 4,
        a_l2_evict_first: bool = False,
        b_l2_evict_last: bool = False,
        b_l2_evict_first: bool = False,
        a_l2_evict_last: bool = False,
        k31_conv_cols: int = 0,
        k31_halo: int = 1,
        k31_wload: int = 1,
        k31_side: int = 1,
        k31_planes_mode: int = 0,
        k31_pack: int = 0,
        k3_stamp: int = 0,
        k3_drain: int = 0,
        k3_swz: int = 1,
        k3_rast_m: bool = True,
        k3_sfprobe: int = 0,
        k3_epiprobe: int = 0,
        k3_sf2: int = 0,
        k3_grp: int = 0,
        k3_mixed=None,
    ):
        """Initializes the configuration for a Blackwell dense GEMM kernel.

        This configuration includes several key aspects:

        1.  MMA Instruction Settings (tcgen05):
            - acc_dtype: Data types for MMA accumulator, always set to Float32
            - sf_vec_size: Scalefactor A/B vector size.
            - mma_tiler_mn: The (M, N) shape of the MMA instruction tiler.

        2.  Cluster Shape:
            - cluster_shape_mn: The (ClusterM, ClusterN) shape of the CTA cluster.

        Args:
            sf_vec_size (int): Scalefactor vector size.
            mma_tiler_mn (Tuple[int, int]): Shape of the Matrix Multiply-Accumulate (MMA) tile (M, N).
            cluster_shape_mn (Tuple[int, int]): Cluster dimensions (M, N) for parallel processing.
            per_token_alpha (Optional[str]): ``None`` for a scalar alpha, else
                the extent ``alpha`` holds one scale per coordinate of: ``"m"``
                per row of C, ``"n"`` per column (callers that swap A and B).
            mma_inst_tile_k (int): MMA K instructions per pipeline stage (4 or 8).
            a_l2_evict_first (bool): issue the A (and SFA) TMA loads with an L2
                ``evict_first`` policy: A is streamed exactly once per CTA.
            b_l2_evict_last (bool): issue the B (and SFB) TMA loads with an L2
                ``evict_last`` policy: every CTA of a column re-reads the tile.
            b_l2_evict_first (bool): issue the B (and SFB) TMA loads with an L2
                ``evict_first`` policy (B streamed once, e.g. weights without
                swap_ab when M fits one tile). Exclusive with b_l2_evict_last.
        """

        self.per_token_alpha = per_token_alpha
        assert k3_stamp == 0, 'no stamps in the R2 chain'
        self.k3_stamp = k3_stamp  # schedule knobs
        self.k3_drain = k3_drain
        assert k3_drain == 0, 'k3_drain is not supported'
        self.k3_swz = k3_swz
        self.k3_rast_m = k3_rast_m
        self.k3_sfprobe = k3_sfprobe    # PROBE (wrong numerics): SF smem->TMEM copies on k-block 0 only
        self.k3_epiprobe = k3_epiprobe  # PROBE (no C written): epilogue releases the accumulator at once
        self.k3_mixed = tuple(k3_mixed)  # preferred cluster (fallback = cluster_shape_mn)
        self.k3_sf2 = k3_sf2            # 1: two SF TMEM stages (k-block parity); the overlap grows to 2 x SF cols
        self.k3_grp = k3_grp            # >0: N-major M groups of k3_grp clusters, short last group (k3_swz 1)
        self.k31_conv_cols = k31_conv_cols  # epilogue conv
        self.k31_halo = k31_halo    # 0 none (lanes 0-2 wrong: attribution only), 1 branch loads, 2 asm-predicated
        self.k31_wload = k31_wload  # 0 constant taps (attribution only), 1 per element, 2 batches of 8
        self.k31_side = k31_side    # 0 no flags / side stores (attribution only), 1 on
        self.k31_planes_mode = k31_planes_mode  # planes output
        self.k31_pack = k31_pack    # 1: v3 packed-pair path (bf16x2 shuffles, f32x2 FIR, interleaved taps)
        if mma_inst_tile_k not in (4, 8):
            raise ValueError(f"mma_inst_tile_k must be 4 or 8, got {mma_inst_tile_k}")
        # MMA K instructions per pipeline stage: 4 (K tile 256 for FP4) or 8
        # (K tile 512, a 256 B TMA row per operand row; used for narrow N tiles
        # whose weight stream is DRAM-efficiency bound).
        self.mma_inst_tile_k = mma_inst_tile_k
        if b_l2_evict_first and b_l2_evict_last:
            raise ValueError("b_l2_evict_first and b_l2_evict_last are exclusive")
        if a_l2_evict_first and a_l2_evict_last:
            raise ValueError("a_l2_evict_first and a_l2_evict_last are exclusive")
        self.a_l2_evict_last = a_l2_evict_last
        self.a_l2_evict_first = a_l2_evict_first
        self.b_l2_evict_last = b_l2_evict_last
        self.b_l2_evict_first = b_l2_evict_first
        self.acc_dtype = cutlass.Float32
        self.sf_vec_size = sf_vec_size
        self.use_2cta_instrs = mma_tiler_mn[0] == 256
        self.cluster_shape_mn = cluster_shape_mn
        # K dimension is deferred in _setup_attributes
        self.mma_tiler = (*mma_tiler_mn, 1)
        self.use_prefetch = use_prefetch
        self.enable_pdl = enable_pdl
        self.cta_group = (
            tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE
        )

        self.occupancy = 1
        # Set specialized warp ids
        self.epilog_warp_id = (
            0,
            1,
            2,
            3,
        )
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.threads_per_cta = 32 * len(
            (self.mma_warp_id, self.tma_warp_id, *self.epilog_warp_id)
        )
        # Set barrier id for cta sync, epilogue sync and tmem ptr sync
        self.cta_sync_bar_id = 0
        self.epilog_sync_bar_id = 1
        self.tmem_ptr_sync_bar_id = 2
        # NamedBarrier equivalents of the two ids above, for subclasses written
        # against the newer CuTe DSL API that take the object rather than the id.
        self.epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=self.epilog_sync_bar_id,
            num_threads=32 * len(self.epilog_warp_id),
        )
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_ptr_sync_bar_id,
            num_threads=32 * len((self.mma_warp_id, *self.epilog_warp_id)),
        )
        self.smem_capacity = utils.get_smem_capacity_in_bytes("sm_100")
        SM100_TMEM_CAPACITY_COLUMNS = 512
        self.num_tmem_alloc_cols = SM100_TMEM_CAPACITY_COLUMNS

    def _setup_attributes(self):
        """Set up configurations that are dependent on GEMM inputs

        This method configures various attributes based on the input tensor properties
        (data types, leading dimensions) and kernel settings:
        - Configuring tiled MMA
        - Computing MMA/cluster/tile shapes
        - Computing cluster layout
        - Computing multicast CTAs for A/B/SFA/SFB
        - Computing epilogue subtile
        - Setting up A/B/SFA/SFB/C stage counts in shared memory
        - Computing A/B/SFA/SFB/C shared memory layout
        - Computing tensor memory allocation columns
        """
        # Compute mma instruction shapes
        mma_inst_bits_k = 256
        # (MMA_Tile_Shape_M, MMA_Tile_Shape_N, MMA_Inst_Shape_K)
        self.mma_inst_shape_mnk = (
            self.mma_tiler[0],
            self.mma_tiler[1],
            mma_inst_bits_k // self.a_dtype.width,
        )
        # (CTA_Tile_Shape_M, Round_Up(MMA_Tile_Shape_N, 128), MMA_Inst_Shape_K)
        self.mma_inst_shape_mnk_sfb = (
            self.mma_inst_shape_mnk[0] // (2 if self.use_2cta_instrs else 1),
            cute.round_up(self.mma_inst_shape_mnk[1], 128),
            self.mma_inst_shape_mnk[2],
        )

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_shape_mnk[:2],
        )

        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            cute.nvgpu.tcgen05.CtaGroup.ONE,
            self.mma_inst_shape_mnk_sfb[:2],
        )

        # Compute mma/cluster/tile shapes
        mma_inst_tile_k = self.mma_inst_tile_k
        self.mma_tiler = (
            self.mma_inst_shape_mnk[0],
            self.mma_inst_shape_mnk[1],
            self.mma_inst_shape_mnk[2] * mma_inst_tile_k,
        )
        self.mma_tiler_sfb = (
            self.mma_inst_shape_mnk_sfb[0],
            self.mma_inst_shape_mnk_sfb[1],
            self.mma_inst_shape_mnk_sfb[2] * mma_inst_tile_k,
        )
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        self.cta_tile_shape_mnk_sfb = (
            self.mma_tiler_sfb[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler_sfb[1],
            self.mma_tiler_sfb[2],
        )
        # Number of CTA N tiles covered by one (128-wide) SFB tile
        self.sfb_sub_tiles_per_tile = max(
            1, self.cta_tile_shape_mnk_sfb[1] // self.cta_tile_shape_mnk[1]
        )
        # The S2T copy of a sub-tile starts up to 31 token rows (16 B each) into
        # the 512 B SF block and reads the same length, so pad sSFB by one block.
        self.sfb_smem_pad_bytes = 512 if self.cta_tile_shape_mnk[1] < 64 else 0

        # Compute cluster layout
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma.thr_id.shape,),
        )
        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma_sfb.thr_id.shape,),
        )

        # Compute number of multicast CTAs for A/B
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.num_mcast_ctas_sfb = cute.size(self.cluster_layout_sfb_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        self.is_sfb_mcast = self.num_mcast_ctas_sfb > 1

        # Compute epilogue subtile
        self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk,
            self.use_2cta_instrs,
            self.c_layout,
            self.c_dtype,
        )

        self.epi_tile_n = cute.size(self.epi_tile[1])

        # Setup A/B/C stage count in shared memory and ACC stage count in tensor memory
        self.num_acc_stage, self.num_ab_stage, self.num_c_stage = self._compute_stages(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.a_major_mode,
            self.b_dtype,
            self.b_major_mode,
            self.epi_tile,
            self.c_dtype,
            self.c_layout,
            self.sf_dtype,
            self.sf_vec_size,
            self.smem_capacity,
            self.occupancy,
            1024 + self.sfb_smem_pad_bytes,
        )

        # Compute A/B/SFA/SFB/C shared memory layout
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.num_ab_stage,
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma,
            self.mma_tiler,
            self.b_dtype,
            self.num_ab_stage,
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            self.num_ab_stage,
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            self.num_ab_stage,
        )
        self.c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.c_dtype,
            self.c_layout,
            self.epi_tile,
            self.num_c_stage,
        )

        self.overlapping_accum = self.num_acc_stage == 1
        sf_atom_mn = 32
        self.num_sfa_tmem_cols = (
            self.cta_tile_shape_mnk[0] // sf_atom_mn
        ) * mma_inst_tile_k
        self.num_sfb_tmem_cols = (
            self.cta_tile_shape_mnk_sfb[1] // sf_atom_mn
        ) * mma_inst_tile_k
        self.num_sf_tmem_cols = self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        self.k3_sf_stage_cols = self.num_sf_tmem_cols
        if self.k3_sf2:
            assert self.overlapping_accum, 'k3_sf2 only for the overlapped (N=256) accumulator'
            self.num_sf_tmem_cols = 2 * self.num_sf_tmem_cols
        self.num_accumulator_tmem_cols = (
            self.cta_tile_shape_mnk[1] * self.num_acc_stage
            if not self.overlapping_accum
            else self.cta_tile_shape_mnk[1] * 2 - self.num_sf_tmem_cols
        )

        # Only when overlapping_accum is enabled, we need to release accumulator buffer early in epilogue
        self.iter_acc_early_release_in_epilogue = (
            self.num_sf_tmem_cols // self.epi_tile_n
        )
        # overlap subtiles, exact (stock rule == this for 48 SF columns)
        self.k3_npre = -(-self.num_sf_tmem_cols // self.epi_tile_n)
        if self.k3_sf2:
            self.iter_acc_early_release_in_epilogue = self.k3_npre - 1

        # TODO: [alel] Currently set prefetch dist to num_ab_stage, we may have more options for prefetch dist auto tuning
        self.prefetch_dist = self.num_ab_stage

    @cute.jit
    def __call__(
        self,
        a_tensor: cute.Tensor,
        b_tensor: cute.Tensor,
        sfa_tensor: cute.Tensor,
        sfb_tensor: cute.Tensor,
        c_tensor: cute.Tensor,
        alpha: cute.Tensor,  # (1,) scalar alpha, or (m,)/(n,) per-token alpha
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
        k31_wptr: cute.Pointer,
        k31_flags: cute.Pointer,
        k31_side: cute.Pointer,
        p_tensor: cute.Tensor,
        epilogue_op: cutlass.Constexpr = lambda x: x,
    ):
        """Execute the GEMM operation in steps:
        - Setup static attributes before smem/grid/tma computation
        - Setup TMA load/store atoms and tensors
        - Compute grid size with regard to hardware constraints
        - Define shared storage for kernel
        - Launch the kernel synchronously

        Args:
            a_tensor (cute.Tensor): Input tensor A
            b_tensor (cute.Tensor): Input tensor B
            sfa_tensor (cute.Tensor): Scale factor tensor A
            sfb_tensor (cute.Tensor): Scale factor tensor B
            c_tensor (cute.Tensor): Output tensor C
            max_active_clusters (cutlass.Constexpr): Maximum number of active clusters
            stream (cuda.CUstream): CUDA stream for asynchronous execution
            epilogue_op (cutlass.Constexpr): Optional elementwise lambda function to apply to the output tensor

        Raises:
            TypeError: If input data types are incompatible with the MMA instruction.
        """
        (
            tiled_mma,
            tiled_mma_sfb,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            tma_atom_c,
            tma_tensor_c,
        ) = self._prepare_tma(
            a_tensor,
            b_tensor,
            sfa_tensor,
            sfb_tensor,
            c_tensor,
        )
        # k3_mixed: the fallback set is what the ctor's cluster shape built; then the preferred one
        self._k3_fb_attrs = {_k: getattr(self, _k) for _k in ('cluster_shape_mn', 'cluster_layout_vmnk', 'cluster_layout_sfb_vmnk', 'num_mcast_ctas_a', 'num_mcast_ctas_b', 'num_mcast_ctas_sfb', 'is_a_mcast', 'is_b_mcast', 'is_sfb_mcast')}
        _k3_fb = (tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, tma_atom_sfa, tma_tensor_sfa,
                  tma_atom_sfb, tma_tensor_sfb)
        self.cluster_shape_mn = self.k3_mixed
        (
            tiled_mma,
            tiled_mma_sfb,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            tma_atom_c,
            tma_tensor_c,
        ) = self._prepare_tma(a_tensor, b_tensor, sfa_tensor, sfb_tensor, c_tensor)
        self._k3_pref_attrs = {_k: getattr(self, _k) for _k in ('cluster_shape_mn', 'cluster_layout_vmnk', 'cluster_layout_sfb_vmnk', 'num_mcast_ctas_a', 'num_mcast_ctas_b', 'num_mcast_ctas_sfb', 'is_a_mcast', 'is_b_mcast', 'is_sfb_mcast')}
        tma_atom_p, tma_tensor_p = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), p_tensor,
            cute.slice_(self.c_smem_layout_staged, (None, None, 0)), self.epi_tile)

        # Compute grid size (swizzle / raster knobs)
        _k3_cs = cute.slice_(self.cta_tile_shape_mnk, (None, None, 0))
        _k3_gc = cute.zipped_divide(c_tensor, tiler=_k3_cs)
        self.tile_sched_params = utils.PersistentTileSchedulerParams(
            _k3_gc[(0, (None, None, None))].shape, (*self.cluster_shape_mn, 1),
            swizzle_size=self.k3_swz, raster_along_m=self.k3_rast_m)
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(self.tile_sched_params, max_active_clusters)
        _k3_fbs = self._k3_fb_attrs['cluster_shape_mn'][0] * self._k3_fb_attrs['cluster_shape_mn'][1]
        grid = (grid[0], grid[1], cutlass.min(grid[2], max_active_clusters * _k3_fbs // (self.k3_mixed[0] * self.k3_mixed[1])))
        self._k3_sched_cl = tuple(self.cluster_shape_mn)
        assert self.k3_grp == 0 or self.k3_swz == 1, 'k3_grp replaces the swizzle'

        self.buffer_align_bytes = 1024

        # Define shared storage for kernel
        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_dealloc_mbar_ptr: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            k31_halo: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 384], 16]
            # (EPI_TILE_M, EPI_TILE_N, STAGE)
            sC: cute.struct.Align[
                cute.struct.MemRange[
                    self.c_dtype,
                    cute.cosize(self.c_smem_layout_staged.outer),
                ],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_M, MMA_K, STAGE)
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)
                ],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_N, MMA_K, STAGE)
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)
                ],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_M, MMA_K, STAGE)
            sSFA: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_N, MMA_K, STAGE)
            sSFB: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype,
                    cute.cosize(self.sfb_smem_layout_staged) + self.sfb_smem_pad_bytes,
                ],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        # Launch the kernel synchronously
        self.kernel(
            tiled_mma,
            tiled_mma_sfb,
            (tma_atom_a, _k3_fb[0]),
            (tma_tensor_a, _k3_fb[1]),
            (tma_atom_b, _k3_fb[2]),
            (tma_tensor_b, _k3_fb[3]),
            (tma_atom_sfa, _k3_fb[4]),
            (tma_tensor_sfa, _k3_fb[5]),
            (tma_atom_sfb, _k3_fb[6]),
            (tma_tensor_sfb, _k3_fb[7]),
            tma_atom_c,
            tma_tensor_c,
            (self._k3_pref_attrs['cluster_layout_vmnk'], self._k3_fb_attrs['cluster_layout_vmnk']),
            (self._k3_pref_attrs['cluster_layout_sfb_vmnk'], self._k3_fb_attrs['cluster_layout_sfb_vmnk']),
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.c_smem_layout_staged,
            self.epi_tile,
            self.tile_sched_params,
            epilogue_op,
            alpha,
            k31_wptr,
            k31_flags,
            k31_side,
            tma_atom_p,
            tma_tensor_p,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.k3_mixed, 1),
            fallback_cluster=(*self._k3_fb_attrs['cluster_shape_mn'], 1),
            smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.enable_pdl,
            smem_merge_branch_allocs=True,
        )
        return

    @cute.jit
    def k31_wrapper(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        k31_wptr: cute.Pointer,
        k31_flags: cute.Pointer,
        k31_side: cute.Pointer,
        k31_planes: cute.Pointer,
        sf_m: cutlass.Int64,
        sf_n: cutlass.Int64,
        sf_k: cutlass.Int64,
        l: cutlass.Constexpr,
        a_sf_ptr: cute.Pointer,
        b_sf_ptr: cute.Pointer,
        alpha_tensor: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        current_stream,
    ):
        """Entry: MXFP8 A [m, k], B [n, k] row-major, C [m, n] BF16; conv weights FP32 [conv_cols, 4],
        flags uint8 [m], side BF16 [m, conv_cols]."""
        m = cute.size(mA, mode=[0])
        k = cute.size(mA, mode=[1])
        n = cute.size(mB, mode=[0])
        a_tensor = cute.make_tensor(mA.iterator, layout=cute.make_ordered_layout((m, k, l), order=(1, 0, 2)))
        b_tensor = cute.make_tensor(mB.iterator, layout=cute.make_ordered_layout((n, k, l), order=(1, 0, 2)))
        c_tensor = cute.make_tensor(mC.iterator, layout=cute.make_ordered_layout((m, n, l), order=(1, 0, 2)))
        p_tensor = cute.make_tensor(k31_planes, layout=cute.make_layout(
            (m, (12288, 3), l), stride=(12288, (1, m * 12288), 3 * m * 12288)))
        sfa_tensor = cute.make_tensor(
            a_sf_ptr, layout=cute.make_ordered_layout((32, 4, sf_m, 4, sf_k, l), order=(2, 1, 4, 0, 3, 5)))
        sfb_tensor = cute.make_tensor(
            b_sf_ptr, layout=cute.make_ordered_layout((32, 4, sf_n, 4, sf_k, l), order=(2, 1, 4, 0, 3, 5)))
        self(a_tensor, b_tensor, sfa_tensor, sfb_tensor, c_tensor, alpha_tensor, max_active_clusters,
             current_stream, k31_wptr, k31_flags, k31_side, p_tensor)


    def _k3_apply(self, attrs):
        for _k, _v in attrs.items():
            setattr(self, _k, _v)

    # k3_mixed: preferred cluster (k3_mixed) where the hardware can place it, else the fallback (the ctor's
    # cluster_shape_mn). BOTH branches use the PREFERRED tile-scheduler params: a fallback cluster is one part of its
    # preferred slot (cta_id_in_cluster = (bidx % pm, bidy % pn)), so the tile space is covered exactly once; only the
    # TMA atoms / multicast masks / cluster layouts differ (trace-time attribute swap).
    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: Tuple[cute.CopyAtom, cute.CopyAtom],
        mA_mkl: Tuple[cute.Tensor, cute.Tensor],
        tma_atom_b: Tuple[cute.CopyAtom, cute.CopyAtom],
        mB_nkl: Tuple[cute.Tensor, cute.Tensor],
        tma_atom_sfa: Tuple[cute.CopyAtom, cute.CopyAtom],
        mSFA_mkl: Tuple[cute.Tensor, cute.Tensor],
        tma_atom_sfb: Tuple[cute.CopyAtom, cute.CopyAtom],
        mSFB_nkl: Tuple[cute.Tensor, cute.Tensor],
        tma_atom_c: Optional[cute.CopyAtom],
        mC_mnl: cute.Tensor,
        cluster_layout_vmnk: Tuple[cute.Layout, cute.Layout],
        cluster_layout_sfb_vmnk: Tuple[cute.Layout, cute.Layout],
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        c_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout, None],
        epi_tile: cute.Tile,
        tile_sched_params: utils.PersistentTileSchedulerParams,
        epilogue_op: cutlass.Constexpr,
        alpha: cute.Tensor,
        k31_wptr: cute.Pointer,
        k31_flags: cute.Pointer,
        k31_side: cute.Pointer,
        tma_atom_p: cute.CopyAtom,
        mP_mnl: cute.Tensor,
    ):
        _k3_cx, _k3_cy, _k3_cz = cute.arch.block_in_cluster_dim()
        if _k3_cy == self.k3_mixed[1]:
            self._k3_apply(self._k3_pref_attrs)
            self.kernel_impl(tiled_mma, tiled_mma_sfb, tma_atom_a[0], mA_mkl[0], tma_atom_b[0], mB_nkl[0],
                             tma_atom_sfa[0], mSFA_mkl[0], tma_atom_sfb[0], mSFB_nkl[0], tma_atom_c, mC_mnl,
                             cluster_layout_vmnk[0], cluster_layout_sfb_vmnk[0], a_smem_layout_staged,
                             b_smem_layout_staged, sfa_smem_layout_staged, sfb_smem_layout_staged, c_smem_layout_staged,
                             epi_tile, tile_sched_params, epilogue_op, alpha, k31_wptr, k31_flags, k31_side, tma_atom_p, mP_mnl)
        else:
            self._k3_apply(self._k3_fb_attrs)
            self.kernel_impl(tiled_mma, tiled_mma_sfb, tma_atom_a[1], mA_mkl[1], tma_atom_b[1], mB_nkl[1],
                             tma_atom_sfa[1], mSFA_mkl[1], tma_atom_sfb[1], mSFB_nkl[1], tma_atom_c, mC_mnl,
                             cluster_layout_vmnk[1], cluster_layout_sfb_vmnk[1], a_smem_layout_staged,
                             b_smem_layout_staged, sfa_smem_layout_staged, sfb_smem_layout_staged, c_smem_layout_staged,
                             epi_tile, tile_sched_params, epilogue_op, alpha, k31_wptr, k31_flags, k31_side, tma_atom_p, mP_mnl)
        self._k3_apply(self._k3_pref_attrs)

    # GPU device kernel
    @cute.jit
    def kernel_impl(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        tma_atom_c: Optional[cute.CopyAtom],
        mC_mnl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        c_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout, None],
        epi_tile: cute.Tile,
        tile_sched_params: utils.PersistentTileSchedulerParams,
        epilogue_op: cutlass.Constexpr,
        alpha: cute.Tensor,
        k31_wptr: cute.Pointer,
        k31_flags: cute.Pointer,
        k31_side: cute.Pointer,
        tma_atom_p: cute.CopyAtom,
        mP_mnl: cute.Tensor,
    ):
        """
        GPU device kernel performing the Persistent batched GEMM computation.
        """
        # Keep alpha in FP32 for precision: the accumulator is in FP32 and alpha
        # may be a very small scaling factor. Converting to c_dtype (e.g., FP16)
        # before multiplication could cause overflow when acc values are large.
        # In per-token mode the epilogue folds the scale into the accumulators
        # once the output coordinate is known, so this stays neutral.
        if cutlass.const_expr(self.per_token_alpha is not None):
            alpha_value = cutlass.Float32(1.0)
        else:
            alpha_value = alpha[0].to(cutlass.Float32)

        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)

        #
        # Prefetch tma desc
        #
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)
            cpasync.prefetch_descriptor(tma_atom_c)

        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

        #
        # Setup cta/thread coordinates
        #
        # Coords inside cluster
        bidx, bidy, bidz = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(
            cute.arch.block_idx_in_cluster()
        )
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )
        block_in_cluster_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )
        # Coord inside cta
        tidx, _, _ = cute.arch.thread_idx()
        _k3_gdx, _k3_gdy, _k3_gdz = cute.arch.grid_dim()
        k3_cta = bidx + bidy * _k3_gdx + bidz * _k3_gdx * _k3_gdy
        k3_base = _I64(0)

        #
        # Alloc and init: a+b full/empty, accumulator full/empty, tensor memory dealloc barrier
        #
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        tmem_dealloc_mbar_ptr = storage.tmem_dealloc_mbar_ptr.ptr
        tmem_holding_buf = storage.tmem_holding_buf.ptr

        # Initialize mainloop ab_pipeline (barrier) and states
        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_tma_producer
        )
        ab_pipeline = PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        # Initialize acc_pipeline (barrier) and states
        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_threads = len(self.epilog_warp_id) * (
            2 if use_2cta_instrs else 1
        )
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_acc_consumer_threads
        )
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        # Tensor memory dealloc barrier init
        if use_2cta_instrs:
            if warp_idx == self.tma_warp_id:
                num_tmem_dealloc_threads = 32
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(
                        tmem_dealloc_mbar_ptr, num_tmem_dealloc_threads
                    )
        cute.arch.mbarrier_init_fence()

        # Cluster arrive after barrier init
        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_arrive_relaxed(aligned=True)

        #
        # Setup smem tensor A/B/SFA/SFB/C
        #
        # (EPI_TILE_M, EPI_TILE_N, STAGE)
        sC = storage.sC.get_tensor(
            c_smem_layout_staged.outer, swizzle=c_smem_layout_staged.inner
        )
        k31_halo = storage.k31_halo.get_tensor(cute.make_layout((384,)))
        k31_hbase = cutlass.Int32(k31_halo.iterator.toint())
        # (MMA, MMA_M, MMA_K, STAGE)
        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        # (MMA, MMA_N, MMA_K, STAGE)
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        # (MMA, MMA_M, MMA_K, STAGE)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        # (MMA, MMA_N, MMA_K, STAGE)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        #
        # Compute multicast mask for A/B/SFA/SFB buffer full
        #
        a_full_mcast_mask = None
        b_full_mcast_mask = None
        sfa_full_mcast_mask = None
        sfb_full_mcast_mask = None
        if cutlass.const_expr(self.is_a_mcast or self.is_b_mcast or use_2cta_instrs):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )
            sfa_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            sfb_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_sfb_vmnk, block_in_cluster_coord_sfb_vmnk, mcast_mode=1
            )

        #
        # Local_tile partition global tensors
        #
        # (bM, bK, RestM, RestK, RestL)
        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        # (bN, bK, RestN, RestK, RestL)
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        # (bM, bK, RestM, RestK, RestL)
        gSFA_mkl = cute.local_tile(
            mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        # (bN, bK, RestN, RestK, RestL)
        gSFB_nkl = cute.local_tile(
            mSFB_nkl,
            cute.slice_(self.mma_tiler_sfb, (0, None, None)),
            (None, None, None),
        )
        # (bM, bN, RestM, RestN, RestL)
        gC_mnl = cute.local_tile(
            mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
        )
        gP_mnl = cute.local_tile(
            mP_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
        )
        k_block_cnt = cutlass.Int32(cute.size(gA_mkl, mode=[3]))

        #
        # Partition global tensor for TiledMMA_A/B/C
        #
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        thr_mma_sfb = tiled_mma_sfb.get_slice(mma_tile_coord_v)
        # (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
        tCgA = thr_mma.partition_A(gA_mkl)
        # (MMA, MMA_N, MMA_K, RestN, RestK, RestL)
        tCgB = thr_mma.partition_B(gB_nkl)
        # (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        # (MMA, MMA_N, MMA_K, RestN, RestK, RestL)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)
        # (MMA, MMA_M, MMA_N, RestM, RestN, RestL)
        tCgC = thr_mma.partition_C(gC_mnl)
        tCgP = thr_mma.partition_C(gP_mnl)

        if cutlass.const_expr(self.per_token_alpha is not None or self.k31_conv_cols > 0):
            # Identity tensor over C, partitioned like tCgC, so the epilogue can
            # recover each accumulator element's (m, n) coordinate.
            cC_mnl = cute.local_tile(
                cute.make_identity_tensor(mC_mnl.shape),
                cute.slice_(self.mma_tiler, (None, None, 0)),
                (None, None, None),
            )
            # (MMA, MMA_M, MMA_N, RestM, RestN, RestL)
            tCcC = thr_mma.partition_C(cC_mnl)

        #
        # Partition global/shared tensor for TMA load A/B
        #
        # TMA load A partition_S/D
        a_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
        )
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestM, RestK, RestL)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        # TMA load B partition_S/D
        b_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestN, RestK, RestL)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )

        #  TMA load SFA partition_S/D
        sfa_cta_layout = a_cta_layout
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestM, RestK, RestL)
        tAsSFA, tAgSFA = cute.nvgpu.cpasync.tma_partition(
            tma_atom_sfa,
            block_in_cluster_coord_vmnk[2],
            sfa_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(tCgSFA, 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)

        # TMA load SFB partition_S/D
        sfb_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape
        )
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestN, RestK, RestL)
        tBsSFB, tBgSFB = cute.nvgpu.cpasync.tma_partition(
            tma_atom_sfb,
            block_in_cluster_coord_sfb_vmnk[1],
            sfb_cta_layout,
            cute.group_modes(sSFB, 0, 3),
            cute.group_modes(tCgSFB, 0, 3),
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        #
        # Partition shared/tensor memory tensor for TiledMMA_A/B/C
        #
        # (MMA, MMA_M, MMA_K, STAGE)
        tCrA = tiled_mma.make_fragment_A(sA)
        # (MMA, MMA_N, MMA_K, STAGE)
        tCrB = tiled_mma.make_fragment_B(sB)
        # (MMA, MMA_M, MMA_N)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        # (MMA, MMA_M, MMA_N, STAGE)
        if cutlass.const_expr(self.overlapping_accum):
            num_acc_stage_overlapped = 2
            tCtAcc_fake = tiled_mma.make_fragment_C(
                cute.append(acc_shape, num_acc_stage_overlapped)
            )
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_fake = cute.make_tensor(
                tCtAcc_fake.iterator,
                cute.make_layout(
                    tCtAcc_fake.shape,
                    stride=(
                        tCtAcc_fake.stride[0],
                        tCtAcc_fake.stride[1],
                        tCtAcc_fake.stride[2],
                        (256 - self.num_sf_tmem_cols) * tCtAcc_fake.stride[0][1],
                    ),
                ),
            )
        else:
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_fake = tiled_mma.make_fragment_C(
                cute.append(acc_shape, self.num_acc_stage)
            )

        #
        # Cluster wait before tensor memory alloc
        #
        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_wait()
        else:
            cute.arch.barrier(
                barrier_id=self.cta_sync_bar_id, number_of_threads=self.threads_per_cta
            )

        # PDL bookend: griddepcontrol_wait is always emitted; the actual PDL
        # behavior is controlled by use_pdl= in .launch(). The griddepcontrol
        # instructions are effectively no-ops when PDL is not enabled at
        # the driver level.
        griddepcontrol_wait()

        #
        # Specialized TMA load warp
        #
        if warp_idx == self.tma_warp_id:
            #
            # Persistent tile scheduling loop
            #
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()

            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )

            # L2 eviction policies for the operand streams (None = default).
            a_cache_policy = None
            b_cache_policy = None
            if cutlass.const_expr(self.a_l2_evict_first):
                a_cache_policy = _l2_cache_policy("evict_first")
            if cutlass.const_expr(self.a_l2_evict_last):
                a_cache_policy = _l2_cache_policy("evict_last")
            if cutlass.const_expr(self.b_l2_evict_last):
                b_cache_policy = _l2_cache_policy("evict_last")
            if cutlass.const_expr(self.b_l2_evict_first):
                b_cache_policy = _l2_cache_policy("evict_first")

            while work_tile.is_valid_tile:
                # Get tile coord from tile scheduler
                cur_tile_coord = work_tile.tile_idx
                if cutlass.const_expr(self.k3_grp > 0):
                    cur_tile_coord = k3_remap(cur_tile_coord, tile_sched_params, self.k3_grp, self._k3_sched_cl)
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )

                #
                # Slice to per mma tile index
                #
                # ((atom_v, rest_v), RestK)
                tAgA_slice = tAgA[
                    (None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])
                ]
                # ((atom_v, rest_v), RestK)
                tBgB_slice = tBgB[
                    (None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])
                ]

                # ((atom_v, rest_v), RestK)
                tAgSFA_slice = tAgSFA[
                    (None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])
                ]
                slice_n = mma_tile_coord_mnl[1]
                if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                    slice_n = mma_tile_coord_mnl[1] // 2
                elif cutlass.const_expr(self.cta_tile_shape_mnk[1] < 64):
                    # Several narrow N tiles share one 128-wide SFB tile; the MMA
                    # reads its sub-tile through a shifted TMEM address below.
                    slice_n = mma_tile_coord_mnl[1] // self.sfb_sub_tiles_per_tile
                # ((atom_v, rest_v), RestK)
                tBgSFB_slice = tBgSFB[(None, slice_n, None, mma_tile_coord_mnl[2])]

                if cutlass.const_expr(self.use_prefetch):
                    # Prefetch both A and B (default behavior)
                    for pf_k_block in cutlass.range(
                        0, min(self.prefetch_dist, k_block_cnt), unroll=1
                    ):
                        cute.prefetch(
                            tma_atom_a,
                            tAgA_slice[(None, pf_k_block)],
                        )
                        cute.prefetch(
                            tma_atom_b,
                            tBgB_slice[(None, pf_k_block)],
                        )
                        cute.prefetch(
                            tma_atom_sfa,
                            tAgSFA_slice[(None, pf_k_block)],
                        )
                        cute.prefetch(
                            tma_atom_sfb,
                            tBgSFB_slice[(None, pf_k_block)],
                        )

                # Peek (try_wait) AB buffer empty for k_block = prefetch_k_block_cnt
                ab_producer_state.reset_count()
                peek_ab_empty_status = cutlass.Boolean(1)
                if ab_producer_state.count < k_block_cnt:
                    peek_ab_empty_status = ab_pipeline.producer_try_acquire(
                        ab_producer_state
                    )
                #
                # Tma load loop
                #
                for k_block in cutlass.range(0, k_block_cnt, 1, unroll=1):
                    # Conditionally wait for AB buffer empty
                    ab_pipeline.producer_acquire(
                        ab_producer_state, peek_ab_empty_status
                    )

                    # TMA load A/B/SFA/SFB
                    cute.copy(
                        tma_atom_a,
                        tAgA_slice[(None, ab_producer_state.count)],
                        tAsA[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=a_full_mcast_mask,
                        cache_policy=a_cache_policy,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB_slice[(None, ab_producer_state.count)],
                        tBsB[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=b_full_mcast_mask,
                        cache_policy=b_cache_policy,
                    )
                    cute.copy(
                        tma_atom_sfa,
                        tAgSFA_slice[(None, ab_producer_state.count)],
                        tAsSFA[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=sfa_full_mcast_mask,
                        cache_policy=a_cache_policy,
                    )
                    cute.copy(
                        tma_atom_sfb,
                        tBgSFB_slice[(None, ab_producer_state.count)],
                        tBsSFB[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=sfb_full_mcast_mask,
                        cache_policy=b_cache_policy,
                    )

                    if cutlass.const_expr(self.k3_stamp > 0):
                        if (tidx % 32) == 0:
                            if ab_producer_state.count == 0:
                                k3_stamp(k3_base, k3_cta, cutlass.min(tile_sched.num_tiles_executed, 127), 5)
                            if ab_producer_state.count == k_block_cnt - 1:
                                k3_stamp(k3_base, k3_cta, cutlass.min(tile_sched.num_tiles_executed, 127), 6)
                    # Prefetch: Rolling prefetch for next tiles
                    if cutlass.const_expr(self.use_prefetch):
                        if k_block < k_block_cnt - self.prefetch_dist:
                            future_k_block = (
                                ab_producer_state.count + self.prefetch_dist
                            )
                            # Prefetch both A and B (default behavior)
                            cute.prefetch(
                                tma_atom_a,
                                tAgA_slice[(None, future_k_block)],
                            )
                            cute.prefetch(
                                tma_atom_b,
                                tBgB_slice[(None, future_k_block)],
                            )
                            cute.prefetch(
                                tma_atom_sfa,
                                tAgSFA_slice[(None, future_k_block)],
                            )
                            cute.prefetch(
                                tma_atom_sfb,
                                tBgSFB_slice[(None, future_k_block)],
                            )

                    # Peek (try_wait) AB buffer empty for k_block = prefetch_k_block_cnt + k_block + 1
                    ab_producer_state.advance()
                    peek_ab_empty_status = cutlass.Boolean(1)
                    if ab_producer_state.count < k_block_cnt:
                        peek_ab_empty_status = ab_pipeline.producer_try_acquire(
                            ab_producer_state
                        )

                #
                # Advance to next tile
                #
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            #
            # Wait A/B buffer empty
            #
            ab_pipeline.producer_tail(ab_producer_state)

        #
        # Specialized MMA warp
        #
        if warp_idx == self.mma_warp_id:
            #
            # Bar sync for retrieve tensor memory ptr from shared mem
            #
            tmem_ptr_read_threads = 32 * len((self.mma_warp_id, *self.epilog_warp_id))
            cute.arch.barrier(
                barrier_id=self.tmem_ptr_sync_bar_id,
                number_of_threads=tmem_ptr_read_threads,
            )

            #
            # Retrieving tensor memory ptr and make accumulator/SFA/SFB tensor
            #
            # Make accumulator tmem tensor
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype,
                alignment=16,
                ptr_to_buffer_holding_addr=tmem_holding_buf,
            )
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            # Make SFA tmem tensor
            sfa_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols,
                dtype=self.sf_dtype,
            )
            # (MMA, MMA_M, MMA_K)
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)

            # Make SFB tmem tensor
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols,
                dtype=self.sf_dtype,
            )
            # (MMA, MMA_N, MMA_K)
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
            #
            # Partition for S2T copy of SFA/SFB
            #
            tiled_copy_s2t_sfa, tCsSFA_compact_s2t, tCtSFA_compact_s2t = (
                self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
            )
            tiled_copy_s2t_sfb, tCsSFB_compact_s2t, tCtSFB_compact_s2t = (
                self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB)
            )

            #
            # Persistent tile scheduling loop
            #
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()

            ab_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )

            while work_tile.is_valid_tile:
                # Get tile coord from tile scheduler
                cur_tile_coord = work_tile.tile_idx
                if cutlass.const_expr(self.k3_grp > 0):
                    cur_tile_coord = k3_remap(cur_tile_coord, tile_sched_params, self.k3_grp, self._k3_sched_cl)
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )

                if cutlass.const_expr(self.overlapping_accum):
                    acc_stage_index = acc_producer_state.phase ^ 1
                else:
                    acc_stage_index = acc_producer_state.index

                # Set tensor memory buffer for current tile
                # (MMA, MMA_M, MMA_N)
                tCtAcc = tCtAcc_base[(None, None, None, acc_stage_index)]

                # Peek (try_wait) AB buffer full for k_block = 0
                ab_consumer_state.reset_count()
                peek_ab_full_status = cutlass.Boolean(1)
                if ab_consumer_state.count < k_block_cnt and is_leader_cta:
                    peek_ab_full_status = ab_pipeline.consumer_try_wait(
                        ab_consumer_state
                    )

                #
                # Wait for accumulator buffer empty
                #
                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_producer_state)
                if cutlass.const_expr(self.k3_stamp > 0):
                    if (tidx % 32) == 0:
                        k3_stamp(k3_base, k3_cta, cutlass.min(tile_sched.num_tiles_executed, 127), 0)

                tCtSFB_mma = tCtSFB
                tCsSFB_s2t_tile = tCsSFB_compact_s2t
                if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 192):
                    # If this is an ODD tile, shift the TMEM start address for cta_tile_shape_n=192 case by two words (ignores first 64 columns of SFB)
                    offset = (
                        cutlass.Int32(2)
                        if mma_tile_coord_mnl[1] % 2 == 1
                        else cutlass.Int32(0)
                    )
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr
                        + self.num_accumulator_tmem_cols
                        + self.num_sfa_tmem_cols
                        + offset,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)
                elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                    # Move in increments of 64 columns of SFB
                    offset = cutlass.Int32((mma_tile_coord_mnl[1] % 2) * 2)
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr
                        + self.num_accumulator_tmem_cols
                        + self.num_sfa_tmem_cols
                        + offset,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)
                elif cutlass.const_expr(self.cta_tile_shape_mnk[1] < 64):
                    # Sub-tile of the 128-wide SFB tile. SF for token 32*c + l
                    # lives in TMEM column c, lane l: shift the MMA's SFB address
                    # by one column per 32 tokens and start the S2T copy's smem
                    # source at the remaining token row (16 B per row of the
                    # 32x4 SF block) so the sub-tile's first token lands in lane 0.
                    # can_implement limits narrow tiles to a kernel-N extent of
                    # 32, so the column shift below is always 0 in practice: an
                    # odd column shift makes tcgen05.mma fault (misaligned
                    # address), the 64-wide tile above shifts by two columns.
                    tok_off = (
                        mma_tile_coord_mnl[1] % self.sfb_sub_tiles_per_tile
                    ) * self.cta_tile_shape_mnk[1]
                    offset = cutlass.Int32(tok_off // 32)
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr
                        + self.num_accumulator_tmem_cols
                        + self.num_sfa_tmem_cols
                        + offset,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)
                    sSFB_shifted = cute.make_tensor(
                        sSFB.iterator + cutlass.Int32(tok_off % 32) * 16,
                        sSFB.layout,
                    )
                    _, tCsSFB_s2t_tile, _ = self.mainloop_s2t_copy_and_partition(
                        sSFB_shifted, tCtSFB
                    )

                #
                # Reset the ACCUMULATE field for each tile
                #
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

                #
                # Mma mainloop
                #
                for _k_block in range(k_block_cnt):
                    if is_leader_cta:
                        # Conditionally wait for AB buffer full
                        ab_pipeline.consumer_wait(
                            ab_consumer_state, peek_ab_full_status
                        )
                        if cutlass.const_expr(self.k3_stamp > 0):
                            if (tidx % 32) == 0:
                                if ab_consumer_state.count == 0:
                                    k3_stamp(k3_base, k3_cta, cutlass.min(tile_sched.num_tiles_executed, 127), 7)

                        #  Copy SFA/SFB from smem to tmem
                        s2t_stage_coord = (
                            None,
                            None,
                            None,
                            None,
                            ab_consumer_state.index,
                        )
                        tCsSFA_compact_s2t_staged = tCsSFA_compact_s2t[s2t_stage_coord]
                        tCsSFB_compact_s2t_staged = tCsSFB_s2t_tile[s2t_stage_coord]
                        if cutlass.const_expr(self.k3_sf2 > 0):
                            k3_off = (ab_consumer_state.count % 2) * self.k3_sf_stage_cols
                            k3_tSFA = cute.make_tensor(cute.recast_ptr(acc_tmem_ptr + self.num_accumulator_tmem_cols + k3_off, dtype=self.sf_dtype), tCtSFA_layout)
                            k3_tSFB = cute.make_tensor(cute.recast_ptr(acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + k3_off, dtype=self.sf_dtype), tCtSFB_layout)
                            _, _, k3_dA = self.mainloop_s2t_copy_and_partition(sSFA, k3_tSFA)
                            _, _, k3_dB = self.mainloop_s2t_copy_and_partition(sSFB, k3_tSFB)
                        else:
                            k3_tSFA = tCtSFA
                            k3_tSFB = tCtSFB_mma
                            k3_dA = tCtSFA_compact_s2t
                            k3_dB = tCtSFB_compact_s2t
                        k3_do_sf = cutlass.Boolean(True)
                        if cutlass.const_expr(self.k3_sfprobe == 1):
                            k3_do_sf = ab_consumer_state.count == 0
                        if k3_do_sf:
                            cute.copy(tiled_copy_s2t_sfa, tCsSFA_compact_s2t_staged, k3_dA)
                            cute.copy(tiled_copy_s2t_sfb, tCsSFB_compact_s2t_staged, k3_dB)

                        # tCtAcc += tCrA * tCrSFA * tCrB * tCrSFB
                        num_kphases = cute.size(tCrA, mode=[2])
                        for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                            kphase_coord = (
                                None,
                                None,
                                kphase_idx,
                                ab_consumer_state.index,
                            )

                            # Set SFA/SFB tensor to tiled_mma
                            sf_kphase_coord = (None, None, kphase_idx)
                            tiled_mma.set(
                                tcgen05.Field.SFA,
                                k3_tSFA[sf_kphase_coord].iterator,
                            )
                            tiled_mma.set(
                                tcgen05.Field.SFB,
                                k3_tSFB[sf_kphase_coord].iterator,
                            )

                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                tCrA[kphase_coord],
                                tCrB[kphase_coord],
                                tCtAcc,
                            )

                            # Enable accumulate on tCtAcc after first kphase
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

                        # Async arrive AB buffer empty
                        ab_pipeline.consumer_release(ab_consumer_state)

                    # Peek (try_wait) AB buffer full for k_block = k_block + 1
                    ab_consumer_state.advance()
                    peek_ab_full_status = cutlass.Boolean(1)
                    if ab_consumer_state.count < k_block_cnt:
                        if is_leader_cta:
                            peek_ab_full_status = ab_pipeline.consumer_try_wait(
                                ab_consumer_state
                            )

                #
                # Async arrive accumulator buffer full
                #
                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_producer_state)
                if cutlass.const_expr(self.k3_stamp > 0):
                    if (tidx % 32) == 0:
                        k3_stamp(k3_base, k3_cta, cutlass.min(tile_sched.num_tiles_executed, 127), 1)
                acc_producer_state.advance()

                #
                # Advance to next tile
                #
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            #
            # Wait for accumulator buffer empty
            #
            acc_pipeline.producer_tail(acc_producer_state)
        #
        # Specialized epilogue warps
        #
        if warp_idx < self.mma_warp_id:
            #
            # Alloc tensor memory buffer
            #
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.alloc_tmem(
                    self.num_tmem_alloc_cols,
                    tmem_holding_buf,
                    is_two_cta=use_2cta_instrs,
                )

            #
            # Bar sync for retrieve tensor memory ptr from shared memory
            #
            tmem_ptr_read_threads = 32 * len((self.mma_warp_id, *self.epilog_warp_id))
            cute.arch.barrier(
                barrier_id=self.tmem_ptr_sync_bar_id,
                number_of_threads=tmem_ptr_read_threads,
            )

            #
            # Retrieving tensor memory ptr and make accumulator tensor
            #
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype,
                alignment=16,
                ptr_to_buffer_holding_addr=tmem_holding_buf,
            )
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            #
            # Partition for epilogue
            #
            epi_tidx = tidx
            tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = (
                self.epilog_tmem_copy_and_partition(
                    epi_tidx, tCtAcc_base, tCgC, epi_tile, use_2cta_instrs
                )
            )

            if cutlass.const_expr(self.per_token_alpha is not None):
                # Partitioned like tCgC, so this mirrors the t2r register
                # fragment element for element.
                # (T2R, T2R_M, T2R_N, EPI_M, EPI_N, RestM, RestN, RestL)
                tTR_cC_partitioned = tiled_copy_t2r.get_slice(epi_tidx).partition_D(
                    cute.flat_divide(
                        tCcC[((None, None), 0, 0, None, None, None)], epi_tile
                    )
                )
                alpha_extent = (
                    mC_mnl.shape[0]
                    if cutlass.const_expr(self.per_token_alpha == "m")
                    else mC_mnl.shape[1]
                )
                token_axis = 0 if self.per_token_alpha == "m" else 1
                # Static plan: which fragment elements share a token, and
                # whether the token is constant across the epilogue subtiles.
                _frag_layout = tTR_cC_partitioned.layout
                _frag_shape = _frag_layout.shape
                _frag_stride = _frag_layout.stride
                alpha_plan = _per_token_fragment_plan(
                    tuple(_frag_shape[0:3]), tuple(_frag_stride[0:3]), token_axis
                )
                _subtile_plan = _per_token_fragment_plan(
                    tuple(_frag_shape[3:5]), tuple(_frag_stride[3:5]), token_axis
                )
                alpha_token_per_tile = (
                    alpha_plan is not None
                    and len(alpha_plan[1]) == 1
                    and _subtile_plan is not None
                    and _subtile_plan[1] == [0]
                )

            if cutlass.const_expr(self.k31_conv_cols > 0):
                k31_cC_part = tiled_copy_t2r.get_slice(epi_tidx).partition_D(
                    cute.flat_divide(tCcC[((None, None), 0, 0, None, None, None)], epi_tile)
                )
                k31_m = cute.size(mC_mnl, mode=[0])
                k31_ntot = cute.size(mC_mnl, mode=[1])
                # step gate: flags[0] bit 2 = R2 active this step; else a plain GEMM (raw C everywhere)
                k31_cl = cutlass.Int32(self.k31_conv_cols) * cutlass.Int32((k31_ldu8(k31_flags) >> 2) & 1)
                k31_n = cute.size(tTR_rAcc)
            tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
            tiled_copy_r2s, tRS_rC, tRS_sC = self.epilog_smem_copy_and_partition(
                tiled_copy_t2r, tTR_rC, epi_tidx, sC
            )
            tma_atom_c, bSG_sC, bSG_gC_partitioned = (
                self.epilog_gmem_copy_and_partition(
                    epi_tidx, tma_atom_c, tCgC, epi_tile, sC
                )
            )
            tma_atom_p, _k31_bSG_sP, bSG_gP_partitioned = self.epilog_gmem_copy_and_partition(
                epi_tidx, tma_atom_p, tCgP, epi_tile, sC)

            #
            # Persistent tile scheduling loop
            #
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )

            # Threads/warps participating in tma store pipeline
            c_producer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                32 * len(self.epilog_warp_id),
            )
            c_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.num_c_stage,
                producer_group=c_producer_group,
            )

            while work_tile.is_valid_tile:
                # Get tile coord from tile scheduler
                cur_tile_coord = work_tile.tile_idx
                if cutlass.const_expr(self.k3_grp > 0):
                    cur_tile_coord = k3_remap(cur_tile_coord, tile_sched_params, self.k3_grp, self._k3_sched_cl)
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )

                #
                # Slice to per mma tile index
                #
                # ((ATOM_V, REST_V), EPI_M, EPI_N)
                if cutlass.const_expr(self.k31_conv_cols > 0):
                    k31_cC = k31_cC_part[(None, None, None, None, None, *mma_tile_coord_mnl)]
                    k31_cC = cute.group_modes(k31_cC, 3, cute.rank(k31_cC))
                bSG_gC = bSG_gC_partitioned[
                    (
                        None,
                        None,
                        None,
                        *mma_tile_coord_mnl,
                    )
                ]
                k31_is_conv = mma_tile_coord_mnl[1] * self.cta_tile_shape_mnk[1] < k31_cl
                bSG_gP = bSG_gP_partitioned[(None, None, None, mma_tile_coord_mnl[0],
                                             cutlass.min(mma_tile_coord_mnl[1],
                                                         self.k31_conv_cols // self.cta_tile_shape_mnk[1] - 1),
                                             mma_tile_coord_mnl[2])]
                bSG_gP = cute.group_modes(bSG_gP, 1, cute.rank(bSG_gP))

                if cutlass.const_expr(self.per_token_alpha is not None):
                    # (T2R, T2R_M, T2R_N, (EPI_M, EPI_N))
                    tTR_cC = tTR_cC_partitioned[
                        (
                            None,
                            None,
                            None,
                            None,
                            None,
                            *mma_tile_coord_mnl,
                        )
                    ]
                    tTR_cC = cute.group_modes(tTR_cC, 3, cute.rank(tTR_cC))
                    if cutlass.const_expr(alpha_token_per_tile):
                        # Every element this thread holds in this tile has
                        # the same token: one clamped load per tile, applied
                        # through the scalar alpha multiply below.
                        tile_token = tTR_cC[(0, 0, 0, 0)][token_axis]
                        tile_token = cutlass.min(tile_token, alpha_extent - 1)
                        alpha_value = alpha[tile_token].to(cutlass.Float32)

                if cutlass.const_expr(self.overlapping_accum):
                    acc_stage_index = acc_consumer_state.phase
                    reverse_subtile = (
                        cutlass.Boolean(True)
                        if acc_stage_index == 0
                        else cutlass.Boolean(False)
                    )
                else:
                    acc_stage_index = acc_consumer_state.index

                # Set tensor memory buffer for current tile
                # (T2R, T2R_M, T2R_N, EPI_M, EPI_M)
                tTR_tAcc = tTR_tAcc_base[
                    (None, None, None, None, None, acc_stage_index)
                ]

                #
                # Wait for accumulator buffer full
                #
                acc_pipeline.consumer_wait(acc_consumer_state)
                if cutlass.const_expr(self.k3_stamp > 0):
                    if tidx == 0:
                        k3_stamp(k3_base, k3_cta, cutlass.min(tile_sched.num_tiles_executed, 127), 2)

                tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
                if cutlass.const_expr(self.k3_drain > 0 and self.overlapping_accum):
                    # drain: load the overlap subtiles first, release, convert / store later
                    k3_nsub = self.cta_tile_shape_mnk[1] // self.epi_tile_n
                    k3_pre = []
                    for k3_d in cutlass.range_constexpr(self.k3_npre):
                        k3_rs = cutlass.Int32(k3_d)
                        if reverse_subtile:
                            k3_rs = cutlass.Int32(k3_nsub - 1 - k3_d)
                        k3_r = cute.make_rmem_tensor(tTR_rAcc.shape, self.acc_dtype)
                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, k3_rs)], k3_r)
                        k3_pre.append(k3_r)
                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()
                    if cutlass.const_expr(self.k3_stamp > 0):
                        if tidx == 0:
                            k3_stamp(k3_base, k3_cta, cutlass.min(tile_sched.num_tiles_executed, 127), 3)
                bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))

                #
                # Store accumulator to global memory in sub-tiles
                #
                subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
                if cutlass.const_expr(self.k3_epiprobe == 1):
                    subtile_cnt = 0
                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()
                num_prev_subtiles = tile_sched.num_tiles_executed * subtile_cnt

                for subtile_idx in cutlass.range(subtile_cnt):
                    real_subtile_idx = subtile_idx
                    if cutlass.const_expr(self.overlapping_accum):
                        if reverse_subtile:
                            real_subtile_idx = (
                                self.cta_tile_shape_mnk[1] // self.epi_tile_n
                                - 1
                                - subtile_idx
                            )
                    #
                    # Load accumulator from tensor memory buffer to register
                    #
                    if cutlass.const_expr(self.k3_drain > 0 and self.overlapping_accum and subtile_idx < self.k3_npre):
                        tTR_rAcc.store(k3_pre[subtile_idx].load())
                    else:
                        tTR_tAcc_mn = tTR_tAcc[(None, None, None, real_subtile_idx)]
                        cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)

                    #
                    # Async arrive accumulator buffer empty earlier when overlapping_accum is enabled
                    #
                    if cutlass.const_expr(self.overlapping_accum and self.k3_drain == 0):
                        if subtile_idx == self.iter_acc_early_release_in_epilogue:
                            if cutlass.const_expr(self.k3_stamp > 0):
                                if tidx == 0:
                                    k3_stamp(k3_base, k3_cta, cutlass.min(tile_sched.num_tiles_executed, 127), 3)
                            # Fence for TMEM load
                            cute.arch.fence_view_async_tmem_load()
                            with cute.arch.elect_one():
                                acc_pipeline.consumer_release(acc_consumer_state)
                            acc_consumer_state.advance()
                    #
                    # Fold the per-token scale into the accumulators
                    #
                    if cutlass.const_expr(
                        self.per_token_alpha is not None and not alpha_token_per_tile
                    ):
                        tTR_cC_subtile = tTR_cC[(None, None, None, real_subtile_idx)]
                        if cutlass.const_expr(alpha_plan is not None):
                            # The fragment's token offsets are static: load
                            # each distinct token once per subtile (clamped so
                            # the rows past the token extent, which the TMA
                            # store drops, never read alpha out of bounds).
                            offsets, distinct = alpha_plan
                            token0 = tTR_cC_subtile[0][token_axis]
                            loaded = {}
                            for d in distinct:
                                tok = cutlass.min(token0 + d, alpha_extent - 1)
                                loaded[d] = alpha[tok].to(cutlass.Float32)
                            for i in cutlass.range_constexpr(len(offsets)):
                                tTR_rAcc[i] = tTR_rAcc[i] * loaded[offsets[i]]
                        else:
                            for i in cutlass.range_constexpr(cute.size(tTR_cC_subtile)):
                                coord = tTR_cC_subtile[i]
                                token = coord[token_axis]
                                token = cutlass.min(token, alpha_extent - 1)
                                tTR_rAcc[i] = tTR_rAcc[i] * alpha[token].to(
                                    cutlass.Float32
                                )

                    # epilogue conv: KDA causal conv on the q|k|v columns, in place (see the module docstring)
                    if cutlass.const_expr(self.k31_conv_cols > 0):
                        k31_sub = k31_cC[(None, None, None, real_subtile_idx)]
                        k31_crd = k31_sub[0]
                        k31_row = k31_crd[0]
                        k31_c0 = k31_crd[1]
                        if k31_c0 < k31_cl:
                            k31_lane = tidx % 32
                            k31_wp = (tidx // 32) % 4
                            k31_keep = _U32(0)
                            k31_save = _U32(0)
                            if cutlass.const_expr(self.k31_pack >= 1):
                              k31_fl = k31_ldu8(k31_flags + _I64(cutlass.min(k31_row, k31_m - 1)))
                              k31_keep = k31_fl & 1
                              k31_save = (k31_fl >> 1) & 1
                              if k31_row >= k31_m:
                                  k31_save = _U32(0)
                              (_k31_conv_subtile_pairs4 if self.k31_pack == 2 else _k31_conv_subtile_pairs)(
                                  tTR_rAcc, k31_n, k31_lane, k31_wp, k31_hbase, k31_wptr, k31_c0, k31_keep, k31_save,
                                  k31_side + (_I64(cutlass.min(k31_row, k31_m - 1)) * _I64(k31_ntot)
                                              + _I64(k31_c0)),
                                  self.epilog_sync_bar_id, 32 * len(self.epilog_warp_id))
                            else:
                                if cutlass.const_expr(self.k31_side == 1):
                                    k31_fl = k31_ldu8(k31_flags + _I64(cutlass.min(k31_row, k31_m - 1)))
                                    k31_keep = k31_fl & 1
                                    k31_save = (k31_fl >> 1) & 1
                                    if k31_row >= k31_m:
                                        k31_save = _U32(0)
                                for k31_i in cutlass.range_constexpr(k31_n):
                                    tTR_rAcc[k31_i] = k31_bf16r(tTR_rAcc[k31_i])
                                if cutlass.const_expr(self.k31_halo > 0):
                                    if k31_lane >= 29:
                                        for k31_i in cutlass.range_constexpr(k31_n):
                                            k31_halo[(k31_wp * 3 + k31_lane - 29) * 32 + k31_i] = tTR_rAcc[k31_i]
                                if cutlass.const_expr(self.k31_side == 1):
                                    k31_sp = k31_side + (_I64(cutlass.min(k31_row, k31_m - 1)) * _I64(self.k31_conv_cols)
                                                         + _I64(k31_c0))
                                    for k31_i in cutlass.range_constexpr(k31_n // 2):
                                        k31_st_bf16x2_if(k31_sp + _I64(2 * k31_i), tTR_rAcc[2 * k31_i],
                                                         tTR_rAcc[2 * k31_i + 1], k31_save)
                                if cutlass.const_expr(self.k31_halo > 0):
                                    cute.arch.barrier(barrier_id=self.epilog_sync_bar_id,
                                                      number_of_threads=32 * len(self.epilog_warp_id))
                                k31_hb = cutlass.max(k31_wp - 1, 0) * 3
                                k31_a1 = k31_hbase + (k31_hb + cutlass.min(k31_lane + 2, 2)) * 128
                                k31_a2 = k31_hbase + (k31_hb + cutlass.min(k31_lane + 1, 2)) * 128
                                k31_a3 = k31_hbase + (k31_hb + cutlass.min(k31_lane, 2)) * 128
                                for k31_b in cutlass.range_constexpr(0, k31_n, 8):
                                    if cutlass.const_expr(self.k31_wload == 2):
                                        k31_ws = _k31_load_ws(k31_wptr, k31_c0, k31_b)
                                    for k31_j in cutlass.range_constexpr(8):
                                        k31_i = k31_b + k31_j
                                        if cutlass.const_expr(self.k31_wload == 2):
                                            k31_w = k31_ws[k31_j]
                                        elif cutlass.const_expr(self.k31_wload == 1):
                                            k31_w = k31_ld4f(k31_wptr + _I64((k31_c0 + k31_i) * 4))
                                        else:
                                            k31_w = (_F32(0.25), _F32(0.5), _F32(-0.25), _F32(1.0))
                                        if cutlass.const_expr(self.k31_halo == 2):
                                            tTR_rAcc[k31_i] = k31_conv_taps2(
                                                tTR_rAcc[k31_i], k31_lane, k31_a1, k31_a2, k31_a3,
                                                k31_w[0], k31_w[1], k31_w[2], k31_w[3], k31_keep, 4 * k31_i)
                                        else:
                                            k31_h1 = _F32(0.0)
                                            k31_h2 = _F32(0.0)
                                            k31_h3 = _F32(0.0)
                                            if cutlass.const_expr(self.k31_halo == 1):
                                                if k31_lane < 3:
                                                    k31_h1 = k31_halo[(k31_hb + cutlass.min(k31_lane + 2, 2)) * 32 + k31_i]
                                                    k31_h2 = k31_halo[(k31_hb + cutlass.min(k31_lane + 1, 2)) * 32 + k31_i]
                                                    k31_h3 = k31_halo[(k31_hb + k31_lane) * 32 + k31_i]
                                            tTR_rAcc[k31_i] = k31_conv_taps(tTR_rAcc[k31_i], k31_h1, k31_h2, k31_h3,
                                                                            k31_lane, k31_w[0], k31_w[1], k31_w[2],
                                                                            k31_w[3], k31_keep)
                    #
                    # Convert to C type
                    #
                    acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load()
                    # Multiply alpha in FP32 before converting to c_dtype to
                    # avoid overflow when c_dtype is FP16 and acc values are large.
                    acc_vec = epilogue_op((alpha_value * acc_vec).to(self.c_dtype))
                    tRS_rC.store(acc_vec)

                    #
                    # Store C to shared memory
                    #
                    c_buffer = (num_prev_subtiles + subtile_idx) % self.num_c_stage
                    cute.copy(
                        tiled_copy_r2s,
                        tRS_rC,
                        tRS_sC[(None, None, None, c_buffer)],
                    )
                    # Fence and barrier to make sure shared memory store is visible to TMA store
                    cute.arch.fence_proxy(
                        "async.shared",
                        space="cta",
                    )
                    epilog_threads = 32 * len(self.epilog_warp_id)
                    cute.arch.barrier(
                        barrier_id=self.epilog_sync_bar_id,
                        number_of_threads=epilog_threads,
                    )

                    #
                    # TMA store C to global memory
                    #
                    if warp_idx == self.epilog_warp_id[0]:
                        if k31_is_conv:
                            cute.copy(tma_atom_p, bSG_sC[(None, c_buffer)], bSG_gP[(None, real_subtile_idx)])
                        else:
                            cute.copy(
                                tma_atom_c,
                                bSG_sC[(None, c_buffer)],
                                bSG_gC[(None, real_subtile_idx)],
                            )
                        # Fence and barrier to make sure shared memory store is visible to TMA store
                        c_pipeline.producer_commit()
                        c_pipeline.producer_acquire()
                    cute.arch.barrier(
                        barrier_id=self.epilog_sync_bar_id,
                        number_of_threads=epilog_threads,
                    )

                if cutlass.const_expr(self.k3_stamp > 0):
                    if tidx == 0:
                        k3_stamp(k3_base, k3_cta, cutlass.min(tile_sched.num_tiles_executed, 127), 4)
                #
                # Async arrive accumulator buffer empty
                #
                if cutlass.const_expr(not self.overlapping_accum):
                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()

                #
                # Advance to next tile
                #
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            #
            # Dealloc the tensor memory buffer
            #
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=use_2cta_instrs)
            epilog_threads = 32 * len(self.epilog_warp_id)
            cute.arch.barrier(
                barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads
            )
            if warp_idx == self.epilog_warp_id[0]:
                if use_2cta_instrs:
                    cute.arch.mbarrier_arrive(
                        tmem_dealloc_mbar_ptr, cta_rank_in_cluster ^ 1
                    )
                    cute.arch.mbarrier_wait(tmem_dealloc_mbar_ptr, 0)
                cute.arch.dealloc_tmem(
                    acc_tmem_ptr, self.num_tmem_alloc_cols, is_two_cta=use_2cta_instrs
                )
            #
            # Wait for C store complete
            #
            c_pipeline.producer_tail()

        griddepcontrol_launch_dependents()

    @staticmethod
    def _compute_grid(
        c: cute.Tensor,
        cta_tile_shape_mnk: Tuple[int, int, int],
        cluster_shape_mn: Tuple[int, int],
        max_active_clusters: cutlass.Constexpr,
    ) -> Tuple[utils.PersistentTileSchedulerParams, Tuple[int, int, int]]:
        """Computes the grid size for the kernel launch.

        This method uses a persistent tile scheduler to determine the grid
        dimensions based on the output tensor shape and hardware constraints.

        Args:
            c (cute.Tensor): The output tensor C.
            cta_tile_shape_mnk (Tuple[int, int, int]): The shape (M, N, K) of the
                CTA tile.
            cluster_shape_mn (Tuple[int, int]): The shape of a CTA cluster.
            max_active_clusters (cutlass.Constexpr): The maximum number of
                active clusters supported by the hardware.

        Returns:
            A tuple containing the tile scheduler parameters and the computed
            grid shape.
        """
        c_shape = cute.slice_(cta_tile_shape_mnk, (None, None, 0))
        gc = cute.zipped_divide(c, tiler=c_shape)
        num_ctas_mnl = gc[(0, (None, None, None))].shape
        cluster_shape_mnl = (*cluster_shape_mn, 1)

        tile_sched_params = utils.PersistentTileSchedulerParams(
            num_ctas_mnl, cluster_shape_mnl
        )
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(
            tile_sched_params, max_active_clusters
        )

        return tile_sched_params, grid

    @staticmethod
    def is_valid_dtypes_and_scale_factor_vec_size(
        ab_dtype: Type[cutlass.Numeric],
        sf_dtype: Type[cutlass.Numeric],
        sf_vec_size: int,
        c_dtype: Type[cutlass.Numeric],
    ) -> bool:
        """Checks if the data types and scale factor vector size are a valid combination.

        Args:
            ab_dtype (Type[cutlass.Numeric]): Data type of operands A and B.
            sf_dtype (Type[cutlass.Numeric]): Data type of the scale factors.
            sf_vec_size (int): Vector size of the scale factors.
            c_dtype (Type[cutlass.Numeric]): Data type of the output tensor C.

        Returns:
            bool: True if the combination is valid, False otherwise.
        """
        is_valid = True

        # Check valid ab_dtype
        if ab_dtype not in {
            cutlass.Float4E2M1FN,
            cutlass.Float8E5M2,
            cutlass.Float8E4M3FN,
        }:
            is_valid = False

        # Check valid sf_vec_size
        if sf_vec_size not in {16, 32}:
            is_valid = False

        # Check valid sf_dtype
        if sf_dtype not in {cutlass.Float8E8M0FNU, cutlass.Float8E4M3FN}:
            is_valid = False

        # Check valid sf_dtype and sf_vec_size combinations
        if sf_dtype == cutlass.Float8E4M3FN and sf_vec_size == 32:
            is_valid = False
        if ab_dtype in {cutlass.Float8E5M2, cutlass.Float8E4M3FN} and sf_vec_size == 16:
            is_valid = False

        # Check valid c_dtype
        if c_dtype not in {
            cutlass.Float32,
            cutlass.Float16,
            cutlass.BFloat16,
            cutlass.Float8E5M2,
            cutlass.Float8E4M3FN,
        }:
            is_valid = False

        return is_valid

    @staticmethod
    def is_valid_layouts(
        ab_dtype: Type[cutlass.Numeric],
        c_dtype: Type[cutlass.Numeric],
        a_major: str,
        b_major: str,
        c_major: str,
    ) -> bool:
        """Checks if the tensor layouts are valid for the given data types.

        Args:
            ab_dtype (Type[cutlass.Numeric]): Data type of operands A and B.
            c_dtype (Type[cutlass.Numeric]): Data type of the output tensor C.
            a_major (str): The major layout of tensor A ('k' or 'm').
            b_major (str): The major layout of tensor B ('k' or 'n').
            c_major (str): The major layout of tensor C ('n' or 'm').

        Returns:
            bool: True if the layouts are valid, False otherwise.
        """
        is_valid = True

        if ab_dtype is cutlass.Float4E2M1FN and not (a_major == "k" and b_major == "k"):
            is_valid = False
        return is_valid

    @staticmethod
    def is_valid_mma_tiler_and_cluster_shape(
        mma_tiler_mn: Tuple[int, int],
        cluster_shape_mn: Tuple[int, int],
    ) -> bool:
        """Checks if the MMA tiler and cluster shape are a valid combination.

        Args:
            mma_tiler_mn (Tuple[int, int]): The (M, N) shape of the MMA tiler.
            cluster_shape_mn (Tuple[int, int]): The (M, N) shape of the CTA cluster.

        Returns:
            bool: True if the combination is valid, False otherwise.
        """
        is_valid = True
        # Skip invalid mma tile shape
        if mma_tiler_mn[0] not in [128, 256]:
            is_valid = False
        if mma_tiler_mn[1] not in [8, 16, 32, 64, 128, 192, 256]:
            is_valid = False
        # Skip illegal cluster shape
        if cluster_shape_mn[0] % (2 if mma_tiler_mn[0] == 256 else 1) != 0:
            is_valid = False
        # Skip invalid cluster shape
        _is_power_of_2 = lambda x: x > 0 and (x & (x - 1)) == 0
        if (
            cluster_shape_mn[0] * cluster_shape_mn[1] > 16
            or cluster_shape_mn[0] <= 0
            or cluster_shape_mn[1] <= 0
            # Special cluster shape check for scale factor multicasts.
            # Due to limited size of scale factors, we can't multicast among more than 4 CTAs.
            or cluster_shape_mn[0] > 4
            or cluster_shape_mn[1] > 4
            or not _is_power_of_2(cluster_shape_mn[0])
            or not _is_power_of_2(cluster_shape_mn[1])
        ):
            is_valid = False
        return is_valid

    @staticmethod
    def is_valid_tensor_alignment(
        m: cutlass.Int64,
        n: cutlass.Int64,
        k: cutlass.Int64,
        l: cutlass.Int64,
        ab_dtype: Type[cutlass.Numeric],
        c_dtype: Type[cutlass.Numeric],
        a_major: str,
        b_major: str,
        c_major: str,
    ) -> bool:
        """Checks if the tensor dimensions are valid for memory alignment.

        Args:
            m (cutlass.Int64): The M dimension of the GEMM problem.
            n (cutlass.Int64): The N dimension of the GEMM problem.
            k (cutlass.Int64): The K dimension of the GEMM problem.
            l (cutlass.Int64): The batch dimension (L) of the GEMM problem.
            ab_dtype (Type[cutlass.Numeric]): Data type of operands A and B.
            c_dtype (Type[cutlass.Numeric]): Data type of the output tensor C.
            a_major (str): The major layout of tensor A ('k' or 'm').
            b_major (str): The major layout of tensor B ('k' or 'n').
            c_major (str): The major layout of tensor C ('n' or 'm').

        Returns:
            bool: True if the tensor alignment is valid, False otherwise.
        """
        is_valid = True

        def check_contigous_16B_alignment(dtype, is_mode0_major, tensor_shape):
            major_mode_idx = 0 if is_mode0_major else 1
            num_major_elements = tensor_shape[major_mode_idx]
            num_contiguous_elements = 16 * 8 // dtype.width
            return num_major_elements % num_contiguous_elements == 0

        if (
            not check_contigous_16B_alignment(ab_dtype, a_major == "m", (m, k, l))
            or not check_contigous_16B_alignment(ab_dtype, b_major == "n", (n, k, l))
            or not check_contigous_16B_alignment(c_dtype, c_major == "m", (m, n, l))
        ):
            is_valid = False
        return is_valid

    @classmethod
    def can_implement(
        cls,
        ab_dtype: Type[cutlass.Numeric],
        sf_dtype: Type[cutlass.Numeric],
        sf_vec_size: int,
        c_dtype: Type[cutlass.Numeric],
        mma_tiler_mn: Tuple[int, int],
        cluster_shape_mn: Tuple[int, int],
        m: cutlass.Int64,
        n: cutlass.Int64,
        k: cutlass.Int64,
        l: cutlass.Int64,
        a_major: str,
        b_major: str,
        c_major: str,
    ) -> bool:
        """Checks if the kernel can implement the given GEMM problem.

        This method aggregates checks for data types, layouts, tile shapes,
        and alignment to determine if the configuration is supported.

        Args:
            ab_dtype (Type[cutlass.Numeric]): Data type of operands A and B.
            sf_dtype (Type[cutlass.Numeric]): Data type of the scale factors.
            sf_vec_size (int): Vector size of the scale factors.
            c_dtype (Type[cutlass.Numeric]): Data type of the output tensor C.
            mma_tiler_mn (Tuple[int, int]): The (M, N) shape of the MMA tiler.
            cluster_shape_mn (Tuple[int, int]): The (M, N) shape of the CTA
                cluster.
            m (cutlass.Int64): The M dimension of the GEMM problem.
            n (cutlass.Int64): The N dimension of the GEMM problem.
            k (cutlass.Int64): The K dimension of the GEMM problem.
            l (cutlass.Int64): The batch dimension (L) of the GEMM problem.
            a_major (str): The major layout of tensor A ('k' or 'm').
            b_major (str): The major layout of tensor B ('k' or 'n').
            c_major (str): The major layout of tensor C ('n' or 'm').

        Returns:
            bool: True if the configuration is supported, False otherwise.
        """
        can_implement = True
        # Skip unsupported types
        if not cls.is_valid_dtypes_and_scale_factor_vec_size(
            ab_dtype, sf_dtype, sf_vec_size, c_dtype
        ):
            can_implement = False
        # Skip unsupported layouts
        if not cls.is_valid_layouts(ab_dtype, c_dtype, a_major, b_major, c_major):
            can_implement = False
        # Skip invalid mma tile shape and cluster shape
        if not cls.is_valid_mma_tiler_and_cluster_shape(mma_tiler_mn, cluster_shape_mn):
            can_implement = False
        # Skip illegal problem shape for load/store alignment
        if not cls.is_valid_tensor_alignment(
            m, n, k, l, ab_dtype, c_dtype, a_major, b_major, c_major
        ):
            can_implement = False

        # Narrow N tiles (8/16/32) read their tokens' scale factors out of the
        # 128-wide SFB tile through the sub-tile addressing in the mainloop:
        # the S2T copy's smem source moves by whole token rows inside the
        # first 32-token group and the MMA's SFB TMEM address moves by one
        # column per 32 tokens. tcgen05.mma faults with a misaligned address
        # when that column shift is odd (offsets 1 and 3 fault; the 64-wide
        # tile's two-column shift is fine), so every sub-tile has to stay in
        # the first 32-token group: the kernel-N extent is limited to 32 and
        # the SFB tile is never multicast. Wider N takes the 64-wide or
        # 128-wide tiles. narrow_tile_ok holds the 32-column bound, shared with
        # the mm_mxfp8 / mm_fp4 runners' pre-launch re-check of replayed tactics.
        if not cls.narrow_tile_ok(mma_tiler_mn[1], n) or (
            mma_tiler_mn[1] < 64 and cluster_shape_mn[1] > 1
        ):
            can_implement = False
        return can_implement

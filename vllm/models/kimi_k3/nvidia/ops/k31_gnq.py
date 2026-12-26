# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Kimi K3 KDA output gated RMSNorm (sigmoid gate, D=128 per head) fused with the
o_proj's MXFP8 activation quantization (VLLM_KIMI_K3_PREFILL_KDA_NORM_QUANT).

Same arithmetic as the stock pair (layer_norm_gated_fwd_kernel, then FlashInfer
mxfp8_e4m3_quantize with swizzled scales): each lane owns 8 consecutive elements
of one row, 16 lanes per row, and the operations follow the stock norm kernel's
order:
  sum of squares  a = fma(x0, x0, x2*x2) + fma(x4, x4, x6*x6) (and the odd lanes),
                  then lo + hi, butterfly adds over lane offsets 8, 4, 2, 1;
  rstd            div.full(1, sqrt.approx.ftz(eps + div.full(sum, 128)));
  y               ((rstd * x) * w) * div.full(1, ex2.approx(g * -log2(e)) + 1),
                  rounded to BF16;
then the MXFP8 quantization of the rounded y (FlashInfer UE8M0 / inverse scale /
clamp / satfinite E4M3; 128x4-swizzled scale bytes; scale rows of the last
128-row tile past M zeroed). The BF16 y is never written. Callers compare the
result with the stock pair before use.
"""

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import dsl_user_op

UNROLL = 4  # default row pairs per warp (loads issued ahead)
THREADS = 128  # 4 warps: fastest in a 1-GPU sweep at M 1111..8192


def _ptx(code, constraints, operands, result, effects, loc=None, ip=None):
    vals = []
    kinds = [c for c in constraints.split(",") if c[:1] not in ("=", "~", "")]
    for _kind, v in zip(kinds, operands):
        if hasattr(v, "toint"):
            v = v.toint(loc=loc, ip=ip)
        vals.append(v.ir_value(loc=loc, ip=ip))
    if isinstance(result, tuple):
        ty = llvm.StructType.get_literal([d.mlir_type for d in result])
    else:
        ty = None if result is None else result.mlir_type
    out = llvm.inline_asm(
        ty,
        vals,
        code,
        constraints,
        has_side_effects=effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    if result is None:
        return None
    if isinstance(result, tuple):
        return tuple(
            d(llvm.extractvalue(d.mlir_type, out, [i], loc=loc, ip=ip))
            for i, d in enumerate(result)
        )
    return result(out)


@dsl_user_op
def _ld4(ptr, pred, *, loc=None, ip=None):
    code = (
        "{ .reg .pred p; setp.ne.u32 p, $5, 0; mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; mov.b32 $3, 0; "
        "@p ld.global.v4.b32 {$0, $1, $2, $3}, [$4]; }"
    )
    return _ptx(
        code, "=r,=r,=r,=r,l,r", (ptr, Uint32(pred)), (Uint32,) * 4, True, loc, ip
    )


@dsl_user_op
def _ld4f(ptr, *, loc=None, ip=None):
    return _ptx(
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        (ptr,),
        (Float32,) * 4,
        True,
        loc,
        ip,
    )


# words w0..w3 = (x0,x1), (x2,x3), (x4,x5), (x6,x7) BF16 pairs (low half first)
_UNPACK = (
    "shl.b32 x0, $1, 16; and.b32 x1, $1, 0xFFFF0000; shl.b32 x2, $2, 16; and.b32 x3, $2, 0xFFFF0000; "
    "shl.b32 x4, $3, 16; and.b32 x5, $3, 0xFFFF0000; shl.b32 x6, $4, 16; and.b32 x7, $4, 0xFFFF0000; "
)


@dsl_user_op
def _sumsq8(w0, w1, w2, w3, *, loc=None, ip=None):
    """Triton's in-thread part verbatim: mul.f32x2 {x2,x3}^2, {x6,x7}^2; fma.rn.f32x2 {x0,x1}^2 + ., {x4,x5}^2 + .;
    add.f32x2; then lo + hi."""
    code = (
        "{ .reg .b32 x0, x1, x2, x3, x4, x5, x6, x7, c0, c1; .reg .b64 A, B, C, D, S1, S2, F1, F2, T; "
        + _UNPACK
        + "mov.b64 A, {x0, x1}; mov.b64 B, {x2, x3}; mov.b64 C, {x4, x5}; mov.b64 D, {x6, x7}; "
        "mul.f32x2 S1, B, B; mul.f32x2 S2, D, D; fma.rn.f32x2 F1, A, A, S1; fma.rn.f32x2 F2, C, C, S2; "
        "add.f32x2 T, F1, F2; mov.b64 {c0, c1}, T; add.f32 $0, c0, c1; }"
    )
    return _ptx(
        code,
        "=f,r,r,r,r",
        (Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3)),
        Float32,
        False,
        loc,
        ip,
    )


@dsl_user_op
def _bfly_add(v, off, *, loc=None, ip=None):
    code = f"{{ .reg .f32 o; shfl.sync.bfly.b32 o, $1, {off}, 31, -1; add.f32 $0, $1, o; }}"
    return _ptx(code, "=f,f", (Float32(v),), Float32, True, loc, ip)


@dsl_user_op
def _bfly_max(v, off, *, loc=None, ip=None):
    code = f"{{ .reg .f32 o; shfl.sync.bfly.b32 o, $1, {off}, 31, -1; max.f32 $0, $1, o; }}"
    return _ptx(code, "=f,f", (Float32(v),), Float32, True, loc, ip)


@dsl_user_op
def _rstd(s, eps, *, loc=None, ip=None):
    code = (
        "{ .reg .f32 v, t, q; div.full.f32 v, $1, 0f43000000; add.f32 t, $2, v; sqrt.approx.ftz.f32 q, t; "
        "div.full.f32 $0, 0f3F800000, q; }"
    )
    return _ptx(code, "=f,f,f", (Float32(s), Float32(eps)), Float32, False, loc, ip)


@dsl_user_op
def _gnorm2(xw, gw, w0, w1, rstd, *, loc=None, ip=None):
    """Two elements: y = bf16(((rstd * x) * w) * div.full(1, ex2.approx(g * -1.4427) + 1)) as BF16-exact FP32 pair
    plus |y| max of the two. Multiplies as mul.f32x2 (per-lane RN, as the stock PTX)."""
    code = (
        "{ .reg .b32 xa, xb, ga, gb, ea, eb, da, db, sa, sb, ya, yb; .reg .b64 X, G, E, C, R, W, S, P, Q, Y; "
        ".reg .b32 hy; "
        "shl.b32 xa, $3, 16; and.b32 xb, $3, 0xFFFF0000; shl.b32 ga, $4, 16; and.b32 gb, $4, 0xFFFF0000; "
        "mov.b32 hy, 0fBFB8AA3B; mov.b64 G, {ga, gb}; mov.b64 C, {hy, hy}; mul.f32x2 E, G, C; "
        "mov.b64 {ea, eb}, E; "
        "ex2.approx.f32 ea, ea; ex2.approx.f32 eb, eb; "
        "add.f32 da, ea, 0f3F800000; add.f32 db, eb, 0f3F800000; div.full.f32 sa, 0f3F800000, da; "
        "div.full.f32 sb, 0f3F800000, db; "
        "mov.b64 X, {xa, xb}; mov.b64 R, {$7, $7}; mov.b64 W, {$5, $6}; mov.b64 S, {sa, sb}; "
        "mul.f32x2 P, R, X; mul.f32x2 Q, P, W; mul.f32x2 Y, Q, S; mov.b64 {ya, yb}, Y; "
        "cvt.rn.bf16x2.f32 hy, yb, ya; shl.b32 $0, hy, 16; and.b32 $1, hy, 0xFFFF0000; "
        "{ .reg .f32 aa, ab; abs.f32 aa, $0; abs.f32 ab, $1; max.f32 $2, aa, ab; } }"
    )
    return _ptx(
        code,
        "=f,=f,=f,r,r,f,f,f",
        (Uint32(xw), Uint32(gw), Float32(w0), Float32(w1), Float32(rstd)),
        (Float32, Float32, Float32),
        False,
        loc,
        ip,
    )


@dsl_user_op
def _fmax(a, b, *, loc=None, ip=None):
    return _ptx(
        "max.f32 $0, $1, $2;",
        "=f,f,f",
        (Float32(a), Float32(b)),
        Float32,
        False,
        loc,
        ip,
    )


@dsl_user_op
def _ue8m0_inv(amax, *, loc=None, ip=None):
    """FlashInfer float_to_ue8m0_fast(amax * fp32(1/448)) -> code, ue8m0_to_inv_scale_fast(code) -> inverse scale."""
    code = (
        "{ .reg .pred p_zero, p_has_mant, p_exp_zero, p_tiny_sub, p_ovf, p_e0; .reg .u32 bits, exp_biased, mantissa, "
        "bump, result; .reg .s32 new_exp; .reg .f32 v; "
        "mul.f32 v, $2, 0f3B124925; setp.le.f32 p_zero, v, 0f00000000; mov.b32 bits, v; shr.b32 exp_biased, bits, 23; "
        "and.b32 exp_biased, exp_biased, 255; and.b32 mantissa, bits, 0x7FFFFF; setp.ne.u32 p_has_mant, mantissa, 0; "
        "selp.u32 bump, 1, 0, p_has_mant; setp.eq.u32 p_exp_zero, exp_biased, 0; setp.le.u32 p_tiny_sub, mantissa, "
        "0x400000; and.pred p_tiny_sub, p_exp_zero, p_tiny_sub; @p_tiny_sub mov.u32 bump, 0; "
        "add.u32 result, exp_biased, bump; setp.gt.u32 p_ovf, result, 254; selp.u32 result, 254, result, p_ovf; "
        "selp.u32 result, 0, result, p_zero; mov.u32 $0, result; "
        "setp.eq.u32 p_e0, result, 0; sub.s32 new_exp, 254, result; max.s32 new_exp, new_exp, 0; "
        "shl.b32 new_exp, new_exp, 23; mov.b32 $1, new_exp; @p_e0 mov.b32 $1, 0f00000000; }"
    )
    return _ptx(code, "=r,=f,f", (Float32(amax),), (Uint32, Float32), False, loc, ip)


@dsl_user_op
def _e4m3x4(v0, v1, v2, v3, inv, *, loc=None, ip=None):
    code = (
        "{ .reg .b32 f0, f1, f2, f3; .reg .b64 A, B, I, PA, PB; .reg .b16 lo, hi; "
        "mov.b64 A, {$1, $2}; mov.b64 B, {$3, $4}; mov.b64 I, {$5, $5}; mul.f32x2 PA, A, I; mul.f32x2 PB, B, I; "
        "mov.b64 {f0, f1}, PA; mov.b64 {f2, f3}, PB; "
        "min.f32 f0, f0, 0f43E00000; max.f32 f0, f0, 0fC3E00000; min.f32 f1, f1, 0f43E00000; "
        "max.f32 f1, f1, 0fC3E00000; min.f32 f2, f2, 0f43E00000; max.f32 f2, f2, 0fC3E00000; "
        "min.f32 f3, f3, 0f43E00000; max.f32 f3, f3, 0fC3E00000; "
        "cvt.rn.satfinite.e4m3x2.f32 lo, f1, f0; cvt.rn.satfinite.e4m3x2.f32 hi, f3, f2; mov.b32 $0, {lo, hi}; }"
    )
    return _ptx(
        code,
        "=r,f,f,f,f,f",
        (Float32(v0), Float32(v1), Float32(v2), Float32(v3), Float32(inv)),
        Uint32,
        False,
        loc,
        ip,
    )


@dsl_user_op
def _st2_if(ptr, a, b, pred, *, loc=None, ip=None):
    code = "{ .reg .pred p; setp.ne.u32 p, $3, 0; @p st.global.v2.b32 [$0], {$1, $2}; }"
    _ptx(
        code,
        "l,r,r,r,~{memory}",
        (ptr, Uint32(a), Uint32(b), Uint32(pred)),
        None,
        True,
        loc,
        ip,
    )


@dsl_user_op
def _st1_if(ptr, a, pred, *, loc=None, ip=None):
    code = "{ .reg .pred p; setp.ne.u32 p, $2, 0; @p st.global.u8 [$0], $1; }"
    _ptx(code, "l,r,r,~{memory}", (ptr, Uint32(a), Uint32(pred)), None, True, loc, ip)


@dsl_user_op
def _st4z_if(ptr, pred, *, loc=None, ip=None):
    code = "{ .reg .pred p; setp.ne.u32 p, $1, 0; @p st.global.b32 [$0], 0; }"
    _ptx(code, "l,r,~{memory}", (ptr, Uint32(pred)), None, True, loc, ip)


class K31GatedNormMxfp8:
    """x [T, 128] BF16 (T = M * H), gate rows at g_ptr + (r // H) * g_stride + (r % H) * 128, w [128] FP32."""

    def __init__(
        self,
        heads: int = 96,
        pdl: bool = False,
        unroll: int = UNROLL,
        threads: int = THREADS,
    ):
        self.H = heads
        self.pdl = pdl
        self.unroll = unroll
        self.threads = threads
        self.pc = (heads * 128 // 32 + 3) // 4 * 4

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        g_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        q_ptr: cute.Pointer,
        sf_ptr: cute.Pointer,
        g_stride: Int32,
        eps: Float32,
        stream,
    ):
        x_ptr = x.iterator
        T = cute.size(x, mode=[0])
        rows_per_cta = (self.threads // 32) * 2 * self.unroll
        M = T // self.H
        padded_m = (M + 127) // 128 * 128
        n_pad_words = (padded_m - M) * (self.pc // 4)
        grid = cute.ceil_div(T, rows_per_cta)
        self.kernel(
            x_ptr, g_ptr, w_ptr, q_ptr, sf_ptr, T, g_stride, eps, n_pad_words
        ).launch(
            grid=(grid, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        g_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        q_ptr: cute.Pointer,
        sf_ptr: cute.Pointer,
        T: Int32,
        g_stride: Int32,
        eps: Float32,
        n_pad_words: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
        lane = tid % 32
        warp = tid // 32
        cl = lane % 16  # column lane: elements 8 * cl .. 8 * cl + 7
        half = lane // 16  # row within the warp's pair
        H = self.H
        pc = self.pc
        M = T // H
        # scale padding rows (M .. padded_m - 1): zero words, spread over the first threads
        gtid = cta * self.threads + tid
        nthr = cute.arch.grid_dim()[0] * self.threads
        for j in cutlass.range(gtid, n_pad_words, nthr):
            prow = M + j // (pc // 4)
            pcg = j % (pc // 4)
            pidx = (
                pcg * 512
                + (prow % 32) * 16
                + ((prow % 128) // 32) * 4
                + (prow // 128) * (128 * pc)
            )
            _st4z_if(sf_ptr + Int64(pidx), 1)
        # pointer offsets are in elements of the pointer's dtype (BF16 x / g, FP32 w, uint8 q / sf)
        wv = _ld4f(w_ptr + Int64(cl * 8))
        wv2 = _ld4f(w_ptr + Int64(cl * 8 + 4))
        w = [wv[0], wv[1], wv[2], wv[3], wv2[0], wv2[1], wv2[2], wv2[3]]
        base_row = cta * ((self.threads // 32) * 2 * self.unroll) + warp * (
            2 * self.unroll
        )
        xs = []
        gs = []
        rows = []
        for u in cutlass.range_constexpr(self.unroll):
            r = base_row + 2 * u + half
            ok = Int32(r < T)
            rr = cutlass.min(r, T - 1)
            xs.append(_ld4(x_ptr + (Int64(rr) * 128 + Int64(cl * 8)), ok))
            goff = Int64(rr // H) * Int64(g_stride) + Int64((rr % H) * 128 + cl * 8)
            gs.append(_ld4(g_ptr + goff, ok))
            rows.append(r)
        for u in cutlass.range_constexpr(self.unroll):
            xw = xs[u]
            gw = gs[u]
            r = rows[u]
            s = _sumsq8(xw[0], xw[1], xw[2], xw[3])
            s = _bfly_add(s, 8)
            s = _bfly_add(s, 4)
            s = _bfly_add(s, 2)
            s = _bfly_add(s, 1)
            rstd = _rstd(s, eps)
            y = []
            amax = Float32(0.0)
            for p in cutlass.range_constexpr(4):
                ya, yb, m2 = _gnorm2(xw[p], gw[p], w[2 * p], w[2 * p + 1], rstd)
                y.append(ya)
                y.append(yb)
                amax = _fmax(amax, m2)
            amax = _bfly_max(amax, 1)
            amax = _bfly_max(amax, 2)
            e, inv = _ue8m0_inv(amax)
            q0 = _e4m3x4(y[0], y[1], y[2], y[3], inv)
            q1 = _e4m3x4(y[4], y[5], y[6], y[7], inv)
            ok = Int32(r < T)
            _st2_if(q_ptr + (Int64(r) * 128 + Int64(cl * 8)), q0, q1, ok)
            tok = r // H
            col = (r % H) * 4 + cl // 4
            sidx = (
                (col % 4)
                + (col // 4) * 512
                + (tok % 32) * 16
                + ((tok % 128) // 32) * 4
                + (tok // 128) * (128 * pc)
            )
            _st1_if(sf_ptr + Int64(sidx), e, Int32((r < T) & (cl % 4 == 0)))
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()


@functools.cache
def _compiled(heads: int, pdl: bool, unroll: int = UNROLL, threads: int = THREADS):
    k = K31GatedNormMxfp8(heads, pdl, unroll, threads)
    p = lambda dt, a: make_ptr(dt, 16, cute.AddressSpace.gmem, a)  # noqa: E731
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    x_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (cute.sym_int(), 128), stride_order=(1, 0), assumed_align=16
    )
    return cute.compile(
        k,
        x_fake,
        p(cutlass.BFloat16, 16),
        p(cutlass.Float32, 16),
        p(cutlass.Uint8, 16),
        p(cutlass.Uint8, 4),
        Int32(1),
        Float32(1e-5),
        stream,
        options="--enable-tvm-ffi",
    )


def supported(x: torch.Tensor, g: torch.Tensor) -> bool:
    """Layouts gnorm_mxfp8 takes: contiguous BF16 x [..., H, 128], g [n, H, 128] with unit inner strides and
    16-byte aligned base and rows."""
    if (
        x.dtype != torch.bfloat16
        or g.dtype != torch.bfloat16
        or x.shape[-1] != 128
        or not x.is_contiguous()
    ):
        return False
    if g.dim() < 2 or g.shape[-1] != 128 or g.stride(-1) != 1 or g.stride(-2) != 128:
        return False
    g3 = g.reshape(-1, g.shape[-2], 128)
    return (
        x.data_ptr() % 16 == 0
        and g3.data_ptr() % 16 == 0
        and (g3.stride(0) * 2) % 16 == 0
        and x.numel() // 128 == g3.shape[0] * g3.shape[1]
    )


def gnorm_mxfp8(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    pdl: bool = False,
    unroll: int = UNROLL,
    threads: int = THREADS,
    out=None,
):
    """x: core_attn_out [..., H, 128] contiguous BF16; g: [n, H, 128] view of the in_proj output (row stride
    g.stride(0), contiguous heads); weight: o_norm weight [128] FP32. Returns (E4M3 [n, H*128] float8_e4m3fn,
    swizzled UE8M0 scales uint8 [ceil(n/128)*128 * H*4 padded])."""
    D = x.shape[-1]
    H = g.shape[-2]
    x2 = x.reshape(-1, D)
    T = x2.shape[0]
    g = g.reshape(-1, H, D)
    assert (
        D == 128
        and x2.is_contiguous()
        and g.stride(2) == 1
        and g.stride(1) == D
        and T % H == 0
    )
    assert weight.dtype == torch.float32 and weight.is_contiguous()
    assert (
        x2.data_ptr() % 16 == 0
        and g.data_ptr() % 16 == 0
        and (g.stride(0) * 2) % 16 == 0
    )
    M = T // H
    pc = (H * 4 + 3) // 4 * 4
    padded_m = (M + 127) // 128 * 128
    if out is None:
        q = torch.empty((M, H * D), dtype=torch.uint8, device=x.device)
        sf = torch.empty((padded_m * pc,), dtype=torch.uint8, device=x.device)
    else:
        q, sf = out
        assert (
            q.dtype == torch.uint8
            and q.shape == (M, H * D)
            and q.is_contiguous()
            and sf.numel() >= padded_m * pc
        )
    if T > 0:
        import tvm_ffi

        fn = _compiled(H, pdl, unroll, threads)
        with tvm_ffi.use_torch_stream():
            fn(
                x2,
                g.data_ptr(),
                weight.data_ptr(),
                q.data_ptr(),
                sf.data_ptr(),
                g.stride(0),
                eps,
            )
    return q.view(torch.float8_e4m3fn), sf

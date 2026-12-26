# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TVM-FFI CuTeDSL PDL fused scaled-residual RMSNorm kernels for ZAYA (SM100).

Drop-in SM100 (Blackwell) acceleration for `_scaled_residual_rms_norm_kernel`
in `norm.py`:
- SM100 256-bit (`ld.global.v8.f32` / `st.global.v8.f32`) FP32 residual loads
  and stores (1024 contiguous bytes/warp, zero stride gaps) + 128-bit
  (`v4.b32`) BF16 loads/stores
- 4-warp (128T) for high-occupancy large-M MXFP8 / `FUSED_FINALIZE` random
  gather (up to 16 CTAs/SM) and 8-warp (256T) for small-M low-latency &
  contiguous norms (replacing Triton's 16-warp kernel)
- BF16x2 register-packed static parameters and packed `norm_in` across the
  single CTA sync (minimizing register pressure, zero spills)
- Zero-SMEM warp-shuffle MXFP8 (32-col UE8M0) quantization with bit-exact
  single-div exponent/inverse-scale computation and 4-byte int32 packing
  (matching `prepare_megamoe._quantize_fp8_groups` and `_pack_bytes`)
- Zero-SMEM warp-shuffle 128-col FP8 group quantization (`GROUP=128`)
- Overlapped `R=256` router-fold loads issued before residual math and finished
  after `sync_threads()` using a single reciprocal + FMAs
- Overlapped `FUSED_FINALIZE=True` random-gather with uniform skip-row
  short-circuit (`perm_row < 0` skips global loads)
- Hardware Programmatic Dependent Launch (`griddepcontrol_launch_dependents`
  / `griddepcontrol_wait`) and zero-overhead TVM-FFI launch (CUDA-graph safe).
"""

from __future__ import annotations

import struct
from collections.abc import Callable
from functools import wraps

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream
from cutlass.cutlass_dsl import dsl_user_op

from .common import _PDL


def _f32_hex(val: float) -> str:
    return "0f" + struct.pack(">f", val).hex()


_ONE_HEX = _f32_hex(1.0)
_FP8_E4M3_MAX_HEX = _f32_hex(448.0)
_EPS_1E10_HEX = _f32_hex(1e-10)


# ---------------------------------------------------------------------------
# Inline-PTX primitives
# ---------------------------------------------------------------------------


def _ptx(
    assembly: str,
    constraints: str,
    operands=(),
    result=None,
    *,
    effects: bool,
    loc=None,
    ip=None,
):
    if isinstance(result, tuple) and len(result) == 1:
        return (
            _ptx(
                assembly,
                constraints,
                operands,
                result[0],
                effects=effects,
                loc=loc,
                ip=ip,
            ),
        )
    if result is None:
        ir_type = None
    elif isinstance(result, tuple):
        ir_type = llvm.StructType.get_literal([dtype.mlir_type for dtype in result])
    else:
        ir_type = result.mlir_type
    value = llvm.inline_asm(
        ir_type,
        [operand.ir_value(loc=loc, ip=ip) for operand in operands],
        assembly,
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
            dtype(llvm.extractvalue(dtype.mlir_type, value, [i], loc=loc, ip=ip))
            for i, dtype in enumerate(result)
        )
    return result(value)


def _asm(result=None, *, pure: bool = False):
    def wrap(fn):
        @dsl_user_op
        @wraps(fn)
        def op(*args, loc=None, ip=None, **kwargs):
            code, constraints, operands, *rest = fn(*args, **kwargs)
            res, fx = (*rest, pure)[:2] if rest else (result, pure)
            kinds = [c for c in constraints.split(",") if c[:1] not in ("=", "~", "")]
            values = []
            for kind, v in zip(kinds, operands, strict=False):
                if hasattr(v, "toint"):
                    v = v.toint(loc=loc, ip=ip)
                    v = Int32(v) if kind == "r" else v
                values.append(v)
            return _ptx(code, constraints, values, res, effects=not fx, loc=loc, ip=ip)

        return op

    return wrap


@_asm((Uint32, Uint32, Uint32, Uint32))
def _ld_u32x4(addr, *, mod: str = ""):
    return (
        f"ld.global{mod}.v4.b32 {{$0,$1,$2,$3}},[$4];",
        "=r,=r,=r,=r,l",
        (Int64(addr),),
    )


@_asm((Uint32, Uint32))
def _ld_u32x2(addr, *, mod: str = ""):
    return f"ld.global{mod}.v2.b32 {{$0,$1}},[$2];", "=r,=r,l", (Int64(addr),)


@_asm((Float32, Float32, Float32, Float32))
def _ld_f32x4(addr, *, mod: str = ""):
    return (
        f"ld.global{mod}.v4.f32 {{$0,$1,$2,$3}},[$4];",
        "=f,=f,=f,=f,l",
        (Int64(addr),),
    )


@_asm((Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32))
def _ld_f32x8(addr, *, mod: str = ""):
    return (
        f"ld.global{mod}.v8.f32 {{$0,$1,$2,$3,$4,$5,$6,$7}},[$8];",
        "=f,=f,=f,=f,=f,=f,=f,=f,l",
        (Int64(addr),),
    )


@_asm(Int32)
def _ld_i32(addr):
    return "ld.global.s32 $0,[$1];", "=r,l", (Int64(addr),)


@_asm(Float32)
def _ld_f32(addr):
    return "ld.global.f32 $0,[$1];", "=f,l", (Int64(addr),)


@_asm(Float32)
def _ld_bf16_f32(addr):
    return (
        "{ .reg .b16 h; ld.global.b16 h,[$1]; cvt.f32.bf16 $0,h; }",
        "=f,l",
        (Int64(addr),),
    )


@_asm()
def _st_u32x4(addr, w0, w1, w2, w3):
    return (
        "st.global.v4.b32 [$0],{$1,$2,$3,$4};",
        "l,r,r,r,r,~{memory}",
        (Int64(addr), Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3)),
    )


@_asm()
def _st_u32x2(addr, w0, w1):
    return (
        "st.global.v2.b32 [$0],{$1,$2};",
        "l,r,r,~{memory}",
        (Int64(addr), Uint32(w0), Uint32(w1)),
    )


@_asm()
def _st_f32x8(addr, f0, f1, f2, f3, f4, f5, f6, f7):
    return (
        "st.global.v8.f32 [$0],{$1,$2,$3,$4,$5,$6,$7,$8};",
        "l,f,f,f,f,f,f,f,f,~{memory}",
        (
            Int64(addr),
            Float32(f0),
            Float32(f1),
            Float32(f2),
            Float32(f3),
            Float32(f4),
            Float32(f5),
            Float32(f6),
            Float32(f7),
        ),
    )


@_asm()
def _st_f32(addr, val):
    return "st.global.f32 [$0],$1;", "l,f,~{memory}", (Int64(addr), Float32(val))


@_asm()
def _st_i32(addr, val):
    return "st.global.s32 [$0],$1;", "l,r,~{memory}", (Int64(addr), Int32(val))


@_asm((Float32, Float32), pure=True)
def _unpack_bf16x2(word):
    return "shl.b32 $0,$2,16; and.b32 $1,$2,0xffff0000;", "=f,=f,r", (Uint32(word),)


@_asm(Uint32, pure=True)
def _pack_bf16x2(lo, hi):
    return "cvt.rn.bf16x2.f32 $0,$2,$1;", "=r,f,f", (Float32(lo), Float32(hi))


@_asm(Float32, pure=True)
def _fma(a, b, c):
    return "fma.rn.f32 $0,$1,$2,$3;", "=f,f,f,f", (Float32(a), Float32(b), Float32(c))


@_asm(Float32, pure=True)
def _fmax(a, b):
    return "max.f32 $0,$1,$2;", "=f,f,f", (Float32(a), Float32(b))


@_asm(Float32, pure=True)
def _fmin(a, b):
    return "min.f32 $0,$1,$2;", "=f,f,f", (Float32(a), Float32(b))


@_asm(Float32, pure=True)
def _fabs(a):
    return "abs.f32 $0,$1;", "=f,f", (Float32(a),)


@_asm(Float32, pure=True)
def _rcp_rn(a):
    return f"div.rn.f32 $0,{_ONE_HEX},$1;", "=f,f", (Float32(a),)


@_asm(Float32, pure=True)
def _rsqrt_rms(sum_sq, eps, *, inv_n_hex: str):
    code = (
        "{ .reg .f32 m, s; "
        f"fma.rn.f32 m, $1, {inv_n_hex}, $2; "
        "sqrt.rn.f32 s, m; "
        f"div.rn.f32 $0, {_ONE_HEX}, s; }}"
    )
    return code, "=f,f,f", (Float32(sum_sq), Float32(eps))


@_asm((Uint32, Float32), pure=True)
def _ue8m0_scale_and_inv(amax):
    """Bit-exact match to `prepare_megamoe._quantize_fp8_groups(..., USE_UE8M0=True)`.

    Since `quant_scale = 2^(exp - 127)` for `1 <= exp <= 254`:
      - `1 <= exp <= 253` -> `1.0 / quant_scale = (254 - exp) << 23`
      - `exp == 254` -> `1.0 / 2^127 = 0x00400000` (subnormal)
    Avoids a second `div.rn.f32` while remaining 100% bit-identical.
    """
    code = (
        "{ .reg .f32 s; .reg .u32 bits, exp, mant, rup, inv_b; "
        ".reg .pred p_nz, p_max; "
        f"div.rn.f32 s, $2, {_FP8_E4M3_MAX_HEX}; "
        "mov.b32 bits, s; "
        "shr.u32 exp, bits, 23; "
        "and.b32 exp, exp, 0xff; "
        "and.b32 mant, bits, 0x7fffff; "
        "setp.ne.u32 p_nz, mant, 0; "
        "selp.u32 rup, 1, 0, p_nz; "
        "add.u32 exp, exp, rup; "
        "max.u32 exp, exp, 1; "
        "min.u32 exp, exp, 254; "
        "mov.u32 $0, exp; "
        "sub.u32 inv_b, 254, exp; "
        "shl.b32 inv_b, inv_b, 23; "
        "setp.eq.u32 p_max, exp, 254; "
        "selp.u32 inv_b, 0x00400000, inv_b, p_max; "
        "mov.b32 $1, inv_b; }"
    )
    return code, "=r,=f,f", (Float32(amax),)


@_asm((Float32, Float32), pure=True)
def _group_fp8_scale_and_inv(amax, fp8_max, *, ue8m0: bool):
    """Exact match to `GROUP > 0` scale math in `norm.py`."""
    if ue8m0:
        code = (
            "{ .reg .f32 s, sc; .reg .u32 bits, exp, mant, rup; .reg .pred p_nz; "
            "div.rn.f32 s, $2, $3; "
            f"max.f32 s, s, {_EPS_1E10_HEX}; "
            "mov.b32 bits, s; "
            "shr.u32 exp, bits, 23; "
            "and.b32 mant, bits, 0x7fffff; "
            "setp.ne.u32 p_nz, mant, 0; "
            "selp.u32 rup, 1, 0, p_nz; "
            "add.u32 exp, exp, rup; "
            "shl.b32 bits, exp, 23; "
            "mov.b32 sc, bits; "
            "mov.f32 $0, sc; "
            f"div.rn.f32 $1, {_ONE_HEX}, sc; }}"
        )
    else:
        code = (
            "{ .reg .f32 sc; "
            "div.rn.f32 sc, $2, $3; "
            "mov.f32 $0, sc; "
            f"div.rn.f32 $1, {_ONE_HEX}, sc; }}"
        )
    return code, "=f,=f,f,f", (Float32(amax), Float32(fp8_max))


@_asm(Uint32, pure=True)
def _pack_fp8x4(f0, f1, f2, f3):
    code = (
        "{ .reg .b16 h0, h1; "
        "cvt.rn.satfinite.e4m3x2.f32 h0, $2, $1; "
        "cvt.rn.satfinite.e4m3x2.f32 h1, $4, $3; "
        "mov.b32 $0, {h0, h1}; }"
    )
    return (
        code,
        "=r,f,f,f,f",
        (Float32(f0), Float32(f1), Float32(f2), Float32(f3)),
    )


# ---------------------------------------------------------------------------
# CuTeDSL SM100 PDL Scaled-Residual RMSNorm Kernel
# ---------------------------------------------------------------------------


class ZayaScaledResidualRmsNormKernel:
    """SM100 256-bit `v8.f32` PDL fused scaled-residual RMSNorm kernel.

    - `num_threads=256` (8 warps, 1 chunk of 8 elems/thread): lowest latency at
      small M and highest bandwidth on contiguous norms.
    - `num_threads=128` (4 warps, 2 chunks of 8 elems/thread): up to 16 CTAs/SM
      for peak large-M MXFP8 and `FUSED_FINALIZE` random-gather throughput.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        num_threads: int = 256,
        use_pdl: bool = True,
        store_out: bool = True,
        store_inv: bool = False,
        fused_finalize: bool = False,
        moe_w_is_f32: bool = False,
        router_dim: int = 0,
        has_mx: bool = False,
        group_fp8: int = 0,
        group_ue8m0: bool = False,
        scales_are_f32: bool = False,
        weight_is_f32: bool = False,
    ):
        assert hidden_size % 128 == 0
        assert num_threads in (128, 256)
        assert hidden_size % (num_threads * 8) == 0
        assert router_dim in (0, 256)
        assert group_fp8 in (0, 128)

        self.hidden_size = hidden_size
        self.num_threads = num_threads
        self.num_warps = num_threads // 32
        self.chunks = hidden_size // (num_threads * 8)
        # 256T: warp 0 (32T x 8 cols = v4.b32); 128T: warps 0..1 (64T x 4 cols = v2.b32)
        self.rtr_threads = 32 if num_threads == 256 else 64
        self.use_pdl = use_pdl
        self.store_out = store_out
        self.store_inv = store_inv
        self.fused_finalize = fused_finalize
        self.moe_w_is_f32 = moe_w_is_f32
        self.router_dim = router_dim
        self.has_mx = has_mx
        self.group_fp8 = group_fp8
        self.group_ue8m0 = group_ue8m0
        self.scales_are_f32 = scales_are_f32
        self.weight_is_f32 = weight_is_f32
        self.inv_n_hex = _f32_hex(1.0 / float(hidden_size))

    @cute.jit
    def __call__(
        self,
        x_ptr: Int64,
        residual_ptr: Int64,
        x_bias_ptr: Int64,
        x_scale_ptr: Int64,
        res_bias_ptr: Int64,
        res_scale_ptr: Int64,
        weight_ptr: Int64,
        out_ptr: Int64,
        res_out_ptr: Int64,
        inv_out_ptr: Int64,
        fold_cols_ptr: Int64,
        fold_inv_ptr: Int64,
        fold_bias_ptr: Int64,
        down_bias_ptr: Int64,
        router_ptr: Int64,
        mx_ptr: Int64,
        mx_scale_ptr: Int64,
        perm_idx_ptr: Int64,
        moe_w_ptr: Int64,
        out_q_ptr: Int64,
        out_scale_ptr: Int64,
        num_tokens: Int32,
        stride_x: Int32,
        stride_cols: Int32,
        mx_stride: Int32,
        mx_scale_stride_m: Int32,
        mx_scale_stride_k: Int32,
        eps: Float32,
        fp8_max: Float32,
        stream,
    ) -> None:
        self.kernel(
            x_ptr,
            residual_ptr,
            x_bias_ptr,
            x_scale_ptr,
            res_bias_ptr,
            res_scale_ptr,
            weight_ptr,
            out_ptr,
            res_out_ptr,
            inv_out_ptr,
            fold_cols_ptr,
            fold_inv_ptr,
            fold_bias_ptr,
            down_bias_ptr,
            router_ptr,
            mx_ptr,
            mx_scale_ptr,
            perm_idx_ptr,
            moe_w_ptr,
            out_q_ptr,
            out_scale_ptr,
            stride_x,
            stride_cols,
            mx_stride,
            mx_scale_stride_m,
            mx_scale_stride_k,
            eps,
            fp8_max,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=(self.num_threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        x_ptr: Int64,
        residual_ptr: Int64,
        x_bias_ptr: Int64,
        x_scale_ptr: Int64,
        res_bias_ptr: Int64,
        res_scale_ptr: Int64,
        weight_ptr: Int64,
        out_ptr: Int64,
        res_out_ptr: Int64,
        inv_out_ptr: Int64,
        fold_cols_ptr: Int64,
        fold_inv_ptr: Int64,
        fold_bias_ptr: Int64,
        down_bias_ptr: Int64,
        router_ptr: Int64,
        mx_ptr: Int64,
        mx_scale_ptr: Int64,
        perm_idx_ptr: Int64,
        moe_w_ptr: Int64,
        out_q_ptr: Int64,
        out_scale_ptr: Int64,
        stride_x: Int32,
        stride_cols: Int32,
        mx_stride: Int32,
        mx_scale_stride_m: Int32,
        mx_scale_stride_k: Int32,
        eps: Float32,
        fp8_max: Float32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        smem = cutlass.memory.SmemAllocator()
        warp_sums = smem.allocate_tensor(Float32, cute.make_layout((self.num_warps,)))

        n_chunks: cutlass.Constexpr[int] = self.chunks
        col_offs = cute.make_rmem_tensor((n_chunks,), Int64)
        for c in cutlass.range_constexpr(n_chunks):
            col_offs[c] = Int64(c * self.num_threads * 8) + Int64(tid) * Int64(8)

        # ------------------------------------------------------------------
        # Stage 0 (pre-PDL-wait): preload static parameters into registers
        # ------------------------------------------------------------------
        if cutlass.const_expr(self.scales_are_f32):
            xb_f = cute.make_rmem_tensor((n_chunks * 8,), Float32)
            xs_f = cute.make_rmem_tensor((n_chunks * 8,), Float32)
            rb_f = cute.make_rmem_tensor((n_chunks * 8,), Float32)
            rs_f = cute.make_rmem_tensor((n_chunks * 8,), Float32)
            for c in cutlass.range_constexpr(n_chunks):
                off4 = col_offs[c] * Int64(4)
                p0, p1, p2, p3, p4, p5, p6, p7 = _ld_f32x8(x_bias_ptr + off4, mod=".nc")
                xb_f[c * 8 + 0], xb_f[c * 8 + 1], xb_f[c * 8 + 2], xb_f[c * 8 + 3] = (
                    p0,
                    p1,
                    p2,
                    p3,
                )
                xb_f[c * 8 + 4], xb_f[c * 8 + 5], xb_f[c * 8 + 6], xb_f[c * 8 + 7] = (
                    p4,
                    p5,
                    p6,
                    p7,
                )
                p0, p1, p2, p3, p4, p5, p6, p7 = _ld_f32x8(
                    x_scale_ptr + off4, mod=".nc"
                )
                xs_f[c * 8 + 0], xs_f[c * 8 + 1], xs_f[c * 8 + 2], xs_f[c * 8 + 3] = (
                    p0,
                    p1,
                    p2,
                    p3,
                )
                xs_f[c * 8 + 4], xs_f[c * 8 + 5], xs_f[c * 8 + 6], xs_f[c * 8 + 7] = (
                    p4,
                    p5,
                    p6,
                    p7,
                )
                p0, p1, p2, p3, p4, p5, p6, p7 = _ld_f32x8(
                    res_bias_ptr + off4, mod=".nc"
                )
                rb_f[c * 8 + 0], rb_f[c * 8 + 1], rb_f[c * 8 + 2], rb_f[c * 8 + 3] = (
                    p0,
                    p1,
                    p2,
                    p3,
                )
                rb_f[c * 8 + 4], rb_f[c * 8 + 5], rb_f[c * 8 + 6], rb_f[c * 8 + 7] = (
                    p4,
                    p5,
                    p6,
                    p7,
                )
                p0, p1, p2, p3, p4, p5, p6, p7 = _ld_f32x8(
                    res_scale_ptr + off4, mod=".nc"
                )
                rs_f[c * 8 + 0], rs_f[c * 8 + 1], rs_f[c * 8 + 2], rs_f[c * 8 + 3] = (
                    p0,
                    p1,
                    p2,
                    p3,
                )
                rs_f[c * 8 + 4], rs_f[c * 8 + 5], rs_f[c * 8 + 6], rs_f[c * 8 + 7] = (
                    p4,
                    p5,
                    p6,
                    p7,
                )
        else:
            xb_p = cute.make_rmem_tensor((n_chunks * 4,), Uint32)
            xs_p = cute.make_rmem_tensor((n_chunks * 4,), Uint32)
            rb_p = cute.make_rmem_tensor((n_chunks * 4,), Uint32)
            rs_p = cute.make_rmem_tensor((n_chunks * 4,), Uint32)
            for c in cutlass.range_constexpr(n_chunks):
                off2 = col_offs[c] * Int64(2)
                q0, q1, q2, q3 = _ld_u32x4(x_bias_ptr + off2, mod=".nc")
                xb_p[c * 4 + 0], xb_p[c * 4 + 1], xb_p[c * 4 + 2], xb_p[c * 4 + 3] = (
                    q0,
                    q1,
                    q2,
                    q3,
                )
                q0, q1, q2, q3 = _ld_u32x4(x_scale_ptr + off2, mod=".nc")
                xs_p[c * 4 + 0], xs_p[c * 4 + 1], xs_p[c * 4 + 2], xs_p[c * 4 + 3] = (
                    q0,
                    q1,
                    q2,
                    q3,
                )
                q0, q1, q2, q3 = _ld_u32x4(res_bias_ptr + off2, mod=".nc")
                rb_p[c * 4 + 0], rb_p[c * 4 + 1], rb_p[c * 4 + 2], rb_p[c * 4 + 3] = (
                    q0,
                    q1,
                    q2,
                    q3,
                )
                q0, q1, q2, q3 = _ld_u32x4(res_scale_ptr + off2, mod=".nc")
                rs_p[c * 4 + 0], rs_p[c * 4 + 1], rs_p[c * 4 + 2], rs_p[c * 4 + 3] = (
                    q0,
                    q1,
                    q2,
                    q3,
                )

        if cutlass.const_expr(self.weight_is_f32):
            nw_f = cute.make_rmem_tensor((n_chunks * 8,), Float32)
            for c in cutlass.range_constexpr(n_chunks):
                off4 = col_offs[c] * Int64(4)
                p0, p1, p2, p3, p4, p5, p6, p7 = _ld_f32x8(weight_ptr + off4, mod=".nc")
                nw_f[c * 8 + 0], nw_f[c * 8 + 1], nw_f[c * 8 + 2], nw_f[c * 8 + 3] = (
                    p0,
                    p1,
                    p2,
                    p3,
                )
                nw_f[c * 8 + 4], nw_f[c * 8 + 5], nw_f[c * 8 + 6], nw_f[c * 8 + 7] = (
                    p4,
                    p5,
                    p6,
                    p7,
                )
        else:
            nw_p = cute.make_rmem_tensor((n_chunks * 4,), Uint32)
            for c in cutlass.range_constexpr(n_chunks):
                off2 = col_offs[c] * Int64(2)
                q0, q1, q2, q3 = _ld_u32x4(weight_ptr + off2, mod=".nc")
                nw_p[c * 4 + 0], nw_p[c * 4 + 1], nw_p[c * 4 + 2], nw_p[c * 4 + 3] = (
                    q0,
                    q1,
                    q2,
                    q3,
                )

        # Preload router-fold static biases (32T x 8 for 256T, 64T x 4 for 128T)
        rt_n: cutlass.Constexpr[int] = self.rtr_threads
        rt_elems: cutlass.Constexpr[int] = 256 // rt_n
        rt_pairs: cutlass.Constexpr[int] = rt_elems // 2
        if cutlass.const_expr(self.router_dim > 0):
            fb_r = cute.make_rmem_tensor((rt_elems,), Float32)
            db_r = cute.make_rmem_tensor((rt_pairs,), Uint32)
            if tid < Int32(rt_n):
                if cutlass.const_expr(rt_n == 32):
                    fb_off = Int64(lane) * Int64(32)
                    fa0, fa1, fa2, fa3 = _ld_f32x4(fold_bias_ptr + fb_off, mod=".nc")
                    fa4, fa5, fa6, fa7 = _ld_f32x4(
                        fold_bias_ptr + fb_off + Int64(16), mod=".nc"
                    )
                    fb_r[0], fb_r[1], fb_r[2], fb_r[3] = fa0, fa1, fa2, fa3
                    fb_r[4], fb_r[5], fb_r[6], fb_r[7] = fa4, fa5, fa6, fa7
                    db0, db1, db2, db3 = _ld_u32x4(
                        down_bias_ptr + Int64(lane) * Int64(16), mod=".nc"
                    )
                    db_r[0], db_r[1], db_r[2], db_r[3] = db0, db1, db2, db3
                else:
                    fa0, fa1, fa2, fa3 = _ld_f32x4(
                        fold_bias_ptr + Int64(tid) * Int64(16), mod=".nc"
                    )
                    fb_r[0], fb_r[1], fb_r[2], fb_r[3] = fa0, fa1, fa2, fa3
                    db0, db1 = _ld_u32x2(
                        down_bias_ptr + Int64(tid) * Int64(8), mod=".nc"
                    )
                    db_r[0], db_r[1] = db0, db1

        # PDL: launch dependents right after static preloads, then wait for producer
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()

        # ------------------------------------------------------------------
        # Stage 1: Overlapped dynamic loads (residual v8.f32 + x + router fold)
        # ------------------------------------------------------------------
        row_i64 = Int64(cta)
        stride_x_b = Int64(stride_x) * Int64(2)
        row_n_bf16_b = Int64(self.hidden_size) * Int64(2)
        row_n_f32_b = Int64(self.hidden_size) * Int64(4)
        stride_cols_b = Int64(stride_cols) * Int64(2)
        res_in_base = residual_ptr + row_i64 * row_n_f32_b
        res_out_base = res_out_ptr + row_i64 * row_n_f32_b

        # Issue 256-bit residual loads FIRST (largest HBM read: 8 KB/row)
        r_raw = cute.make_rmem_tensor((n_chunks * 8,), Float32)
        for c in cutlass.range_constexpr(n_chunks):
            fo = col_offs[c] * Int64(4)
            rv0, rv1, rv2, rv3, rv4, rv5, rv6, rv7 = _ld_f32x8(res_in_base + fo)
            r_raw[c * 8 + 0], r_raw[c * 8 + 1], r_raw[c * 8 + 2], r_raw[c * 8 + 3] = (
                rv0,
                rv1,
                rv2,
                rv3,
            )
            r_raw[c * 8 + 4], r_raw[c * 8 + 5], r_raw[c * 8 + 6], r_raw[c * 8 + 7] = (
                rv4,
                rv5,
                rv6,
                rv7,
            )

        # Load x in parallel (normal or FUSED_FINALIZE with skip short-circuit)
        x_vals = cute.make_rmem_tensor((n_chunks * 8,), Float32)
        if cutlass.const_expr(self.fused_finalize):
            perm_row = _ld_i32(perm_idx_ptr + row_i64 * Int64(4))
            if perm_row >= Int32(0):
                moe_w = Float32(0.0)
                if cutlass.const_expr(self.moe_w_is_f32):
                    moe_w = _ld_f32(moe_w_ptr + row_i64 * Int64(4))
                else:
                    moe_w = _ld_bf16_f32(moe_w_ptr + row_i64 * Int64(2))
                fx_base = x_ptr + Int64(perm_row) * stride_x_b
                fx_raw = cute.make_rmem_tensor((n_chunks * 4,), Uint32)
                for fc in cutlass.range_constexpr(n_chunks):
                    fw0, fw1, fw2, fw3 = _ld_u32x4(fx_base + col_offs[fc] * Int64(2))
                    (
                        fx_raw[fc * 4 + 0],
                        fx_raw[fc * 4 + 1],
                        fx_raw[fc * 4 + 2],
                        fx_raw[fc * 4 + 3],
                    ) = (fw0, fw1, fw2, fw3)
                for fc in cutlass.range_constexpr(n_chunks):
                    for fk in cutlass.range_constexpr(4):
                        fv0, fv1 = _unpack_bf16x2(fx_raw[fc * 4 + fk])
                        # Match norm.py: (x * moe_w).to(bf16).to(f32)
                        fv0, fv1 = _unpack_bf16x2(
                            _pack_bf16x2(fv0 * moe_w, fv1 * moe_w)
                        )
                        x_vals[fc * 8 + fk * 2 + 0] = fv0
                        x_vals[fc * 8 + fk * 2 + 1] = fv1
            else:
                for fj in cutlass.range_constexpr(n_chunks * 8):
                    x_vals[fj] = Float32(0.0)
        else:
            nx_base = x_ptr + row_i64 * stride_x_b
            nx_raw = cute.make_rmem_tensor((n_chunks * 4,), Uint32)
            for nc_i in cutlass.range_constexpr(n_chunks):
                nw0, nw1, nw2, nw3 = _ld_u32x4(nx_base + col_offs[nc_i] * Int64(2))
                (
                    nx_raw[nc_i * 4 + 0],
                    nx_raw[nc_i * 4 + 1],
                    nx_raw[nc_i * 4 + 2],
                    nx_raw[nc_i * 4 + 3],
                ) = (nw0, nw1, nw2, nw3)
            for nc_i in cutlass.range_constexpr(n_chunks):
                for nk in cutlass.range_constexpr(4):
                    nv0, nv1 = _unpack_bf16x2(nx_raw[nc_i * 4 + nk])
                    x_vals[nc_i * 8 + nk * 2 + 0] = nv0
                    x_vals[nc_i * 8 + nk * 2 + 1] = nv1

        # Issue router-fold dynamic loads early (math deferred until AFTER sync!)
        if cutlass.const_expr(self.router_dim > 0):
            roh = cute.make_rmem_tensor((rt_pairs,), Uint32)
            rol = cute.make_rmem_tensor((rt_pairs,), Uint32)
            rqh = cute.make_rmem_tensor((rt_pairs,), Uint32)
            rql = cute.make_rmem_tensor((rt_pairs,), Uint32)
            rfinv = Float32(1.0)
            if tid < Int32(rt_n):
                ro_off = (
                    x_ptr
                    + row_i64 * stride_x_b
                    + row_n_bf16_b
                    + Int64(tid) * Int64(rt_elems * 2)
                )
                rq_off = (
                    fold_cols_ptr
                    + row_i64 * stride_cols_b
                    + Int64(tid) * Int64(rt_elems * 2)
                )
                rfinv = _ld_f32(fold_inv_ptr + row_i64 * Int64(4))
                if cutlass.const_expr(rt_n == 32):
                    roh[0], roh[1], roh[2], roh[3] = _ld_u32x4(ro_off)
                    rol[0], rol[1], rol[2], rol[3] = _ld_u32x4(ro_off + Int64(512))
                    rqh[0], rqh[1], rqh[2], rqh[3] = _ld_u32x4(rq_off)
                    rql[0], rql[1], rql[2], rql[3] = _ld_u32x4(rq_off + Int64(512))
                else:
                    roh[0], roh[1] = _ld_u32x2(ro_off)
                    rol[0], rol[1] = _ld_u32x2(ro_off + Int64(512))
                    rqh[0], rqh[1] = _ld_u32x2(rq_off)
                    rql[0], rql[1] = _ld_u32x2(rq_off + Int64(512))

        # ------------------------------------------------------------------
        # Stage 2: Residual update, 256-bit residual_out store, & RMS sum-sq
        # ------------------------------------------------------------------
        if cutlass.const_expr(self.weight_is_f32):
            norm_in_f = cute.make_rmem_tensor((n_chunks * 8,), Float32)
        else:
            norm_in_p = cute.make_rmem_tensor((n_chunks * 4,), Uint32)

        sq = Float32(0.0)
        for c in cutlass.range_constexpr(n_chunks):
            res_o = cute.make_rmem_tensor((8,), Float32)
            for k in cutlass.range_constexpr(4):
                i0 = c * 8 + k * 2
                i1 = i0 + 1
                if cutlass.const_expr(self.scales_are_f32):
                    xb0, xb1 = xb_f[i0], xb_f[i1]
                    xs0, xs1 = xs_f[i0], xs_f[i1]
                    rb0, rb1 = rb_f[i0], rb_f[i1]
                    rs0, rs1 = rs_f[i0], rs_f[i1]
                else:
                    xb0, xb1 = _unpack_bf16x2(xb_p[c * 4 + k])
                    xs0, xs1 = _unpack_bf16x2(xs_p[c * 4 + k])
                    rb0, rb1 = _unpack_bf16x2(rb_p[c * 4 + k])
                    rs0, rs1 = _unpack_bf16x2(rs_p[c * 4 + k])

                n0 = _fma(r_raw[i0] + rb0, rs0, (x_vals[i0] + xb0) * xs0)
                n1 = _fma(r_raw[i1] + rb1, rs1, (x_vals[i1] + xb1) * xs1)
                res_o[k * 2 + 0] = n0
                res_o[k * 2 + 1] = n1

                if cutlass.const_expr(self.weight_is_f32):
                    norm_in_f[i0] = n0
                    norm_in_f[i1] = n1
                    sq = _fma(n0, n0, sq)
                    sq = _fma(n1, n1, sq)
                else:
                    # Match norm.py: x = residual.to(weight.dtype).to(f32)
                    pk_ni = _pack_bf16x2(n0, n1)
                    norm_in_p[c * 4 + k] = pk_ni
                    s0, s1 = _unpack_bf16x2(pk_ni)
                    sq = _fma(s0, s0, sq)
                    sq = _fma(s1, s1, sq)

            _st_f32x8(
                res_out_base + col_offs[c] * Int64(4),
                res_o[0],
                res_o[1],
                res_o[2],
                res_o[3],
                res_o[4],
                res_o[5],
                res_o[6],
                res_o[7],
            )

        # Single-pass warp + SMEM RMSNorm reduction (1 sync_threads total)
        sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=16)
        sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=8)
        sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=4)
        sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=2)
        sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=1)
        if lane == Int32(0):
            warp_sums[warp] = sq
        cute.arch.sync_threads()

        total_sq = Float32(0.0)
        for w in cutlass.range_constexpr(self.num_warps):
            total_sq = total_sq + warp_sums[w]
        inv = _rsqrt_rms(total_sq, eps, inv_n_hex=self.inv_n_hex)

        if cutlass.const_expr(self.store_inv):  # noqa: SIM102
            if tid == Int32(0):
                _st_f32(inv_out_ptr + row_i64 * Int64(4), inv)

        # ------------------------------------------------------------------
        # Stage 3: Finish router fold, BF16 out store, and FP8/MXFP8 quant
        # ------------------------------------------------------------------
        if cutlass.const_expr(self.router_dim > 0):  # noqa: SIM102
            if tid < Int32(rt_n):
                inv_rfinv = _rcp_rn(rfinv)
                rw = cute.make_rmem_tensor((rt_pairs,), Uint32)
                for rk in cutlass.range_constexpr(rt_pairs):
                    ra0, ra1 = _unpack_bf16x2(roh[rk])
                    rb_0, rb_1 = _unpack_bf16x2(rol[rk])
                    rc0, rc1 = _unpack_bf16x2(rqh[rk])
                    rd0, rd1 = _unpack_bf16x2(rql[rk])
                    db0, db1 = _unpack_bf16x2(db_r[rk])
                    hp0 = _fma(rc0 + rd0, inv_rfinv, (ra0 + rb_0) + fb_r[rk * 2 + 0])
                    hp1 = _fma(rc1 + rd1, inv_rfinv, (ra1 + rb_1) + fb_r[rk * 2 + 1])
                    rw[rk] = _pack_bf16x2(_fma(inv, hp0, db0), _fma(inv, hp1, db1))
                rt_dst = (
                    router_ptr
                    + row_i64 * Int64(self.router_dim * 2)
                    + Int64(tid) * Int64(rt_elems * 2)
                )
                if cutlass.const_expr(rt_n == 32):
                    _st_u32x4(rt_dst, rw[0], rw[1], rw[2], rw[3])
                else:
                    _st_u32x2(rt_dst, rw[0], rw[1])

        out_row_base = out_ptr + row_i64 * row_n_bf16_b
        mx_row_base = mx_ptr + row_i64 * Int64(mx_stride)
        mx_sf_row_base = mx_scale_ptr + row_i64 * Int64(mx_scale_stride_m) * Int64(4)
        mx_sf_sk_b = Int64(mx_scale_stride_k) * Int64(4)
        n_groups_per_row = self.hidden_size // 128
        oq_row_base = out_q_ptr + row_i64 * Int64(self.hidden_size)
        os_row_base = out_scale_ptr + row_i64 * Int64(n_groups_per_row * 4)
        blks_per_chunk: cutlass.Constexpr[int] = self.num_threads // 16

        for c in cutlass.range_constexpr(n_chunks):
            op = cute.make_rmem_tensor((4,), Uint32)
            ov = cute.make_rmem_tensor((8,), Float32)
            for k in cutlass.range_constexpr(4):
                i0 = c * 8 + k * 2
                i1 = i0 + 1
                if cutlass.const_expr(self.weight_is_f32):
                    u0 = norm_in_f[i0] * inv
                    u1 = norm_in_f[i1] * inv
                    w0_f, w1_f = nw_f[i0], nw_f[i1]
                else:
                    ni0, ni1 = _unpack_bf16x2(norm_in_p[c * 4 + k])
                    u0, u1 = _unpack_bf16x2(_pack_bf16x2(ni0 * inv, ni1 * inv))
                    w0_f, w1_f = _unpack_bf16x2(nw_p[c * 4 + k])
                pk = _pack_bf16x2(u0 * w0_f, u1 * w1_f)
                op[k] = pk
                if cutlass.const_expr(self.has_mx or self.group_fp8 > 0):
                    o0, o1 = _unpack_bf16x2(pk)
                    ov[k * 2 + 0] = o0
                    ov[k * 2 + 1] = o1

            if cutlass.const_expr(self.store_out):
                _st_u32x4(
                    out_row_base + col_offs[c] * Int64(2),
                    op[0],
                    op[1],
                    op[2],
                    op[3],
                )

            if cutlass.const_expr(self.has_mx):
                amax = Float32(1.0e-4)
                for j in cutlass.range_constexpr(8):
                    amax = _fmax(amax, _fabs(ov[j]))
                amax = _fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
                amax = _fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
                scale_exp, inv_scale = _ue8m0_scale_and_inv(amax)
                q0 = _pack_fp8x4(
                    ov[0] * inv_scale,
                    ov[1] * inv_scale,
                    ov[2] * inv_scale,
                    ov[3] * inv_scale,
                )
                q1 = _pack_fp8x4(
                    ov[4] * inv_scale,
                    ov[5] * inv_scale,
                    ov[6] * inv_scale,
                    ov[7] * inv_scale,
                )
                _st_u32x2(mx_row_base + col_offs[c], q0, q1)
                e1 = cute.arch.shuffle_sync_bfly(scale_exp, offset=4)
                pair = scale_exp | (e1 << Uint32(8))
                hi_pair = cute.arch.shuffle_sync_bfly(pair, offset=8)
                packed_sf = Int32(pair | (hi_pair << Uint32(16)))
                if (tid & Int32(15)) == Int32(0):
                    mx_blk = Int64(c * blks_per_chunk) + Int64(tid >> Int32(4))
                    _st_i32(mx_sf_row_base + mx_blk * mx_sf_sk_b, packed_sf)

            if cutlass.const_expr(self.group_fp8 > 0):
                amax_g = Float32(1.0e-10)
                for j in cutlass.range_constexpr(8):
                    amax_g = _fmax(amax_g, _fabs(ov[j]))
                amax_g = _fmax(amax_g, cute.arch.shuffle_sync_bfly(amax_g, offset=1))
                amax_g = _fmax(amax_g, cute.arch.shuffle_sync_bfly(amax_g, offset=2))
                amax_g = _fmax(amax_g, cute.arch.shuffle_sync_bfly(amax_g, offset=4))
                amax_g = _fmax(amax_g, cute.arch.shuffle_sync_bfly(amax_g, offset=8))
                g_scale, g_inv = _group_fp8_scale_and_inv(
                    amax_g, fp8_max, ue8m0=self.group_ue8m0
                )
                neg_max = Float32(0.0) - fp8_max
                qv = cute.make_rmem_tensor((8,), Float32)
                for j in cutlass.range_constexpr(8):
                    qv[j] = _fmin(_fmax(ov[j] * g_inv, neg_max), fp8_max)
                gq0 = _pack_fp8x4(qv[0], qv[1], qv[2], qv[3])
                gq1 = _pack_fp8x4(qv[4], qv[5], qv[6], qv[7])
                _st_u32x2(oq_row_base + col_offs[c], gq0, gq1)
                if (tid & Int32(15)) == Int32(0):
                    grp_id = Int64(c * blks_per_chunk) + Int64(tid >> Int32(4))
                    _st_f32(os_row_base + grp_id * Int64(4), g_scale)


# ---------------------------------------------------------------------------
# Compilation cache & Python entrypoint
# ---------------------------------------------------------------------------

_COMPILED_CACHE: dict[tuple, Callable] = {}


def _compile_key(
    hidden_size: int,
    num_threads: int,
    use_pdl: bool,
    store_out: bool,
    store_inv: bool,
    fused_finalize: bool,
    moe_w_is_f32: bool,
    router_dim: int,
    has_mx: bool,
    group_fp8: int,
    group_ue8m0: bool,
    scales_are_f32: bool,
    weight_is_f32: bool,
) -> tuple:
    return (
        hidden_size,
        num_threads,
        use_pdl,
        store_out,
        store_inv,
        fused_finalize,
        moe_w_is_f32,
        router_dim,
        has_mx,
        group_fp8,
        group_ue8m0,
        scales_are_f32,
        weight_is_f32,
    )


def compile_scaled_residual_rms_norm(
    hidden_size: int = 2048,
    num_threads: int = 256,
    use_pdl: bool = True,
    store_out: bool = True,
    store_inv: bool = False,
    fused_finalize: bool = False,
    moe_w_is_f32: bool = False,
    router_dim: int = 0,
    has_mx: bool = False,
    group_fp8: int = 0,
    group_ue8m0: bool = False,
    scales_are_f32: bool = False,
    weight_is_f32: bool = False,
):
    """Compile and cache one TVM-FFI CuTeDSL SM100 PDL norm variant."""
    key = _compile_key(
        hidden_size,
        num_threads,
        use_pdl,
        store_out,
        store_inv,
        fused_finalize,
        moe_w_is_f32,
        router_dim,
        has_mx,
        group_fp8,
        group_ue8m0,
        scales_are_f32,
        weight_is_f32,
    )
    fn = _COMPILED_CACHE.get(key)
    if fn is not None:
        return fn
    kernel = ZayaScaledResidualRmsNormKernel(
        hidden_size=hidden_size,
        num_threads=num_threads,
        use_pdl=use_pdl,
        store_out=store_out,
        store_inv=store_inv,
        fused_finalize=fused_finalize,
        moe_w_is_f32=moe_w_is_f32,
        router_dim=router_dim,
        has_mx=has_mx,
        group_fp8=group_fp8,
        group_ue8m0=group_ue8m0,
        scales_are_f32=scales_are_f32,
        weight_is_f32=weight_is_f32,
    )
    addr = Int64(0)
    i32 = Int32(1)
    f32 = Float32(1e-5)
    fn = cute.compile(
        kernel,
        *(addr,) * 21,
        *(i32,) * 6,
        f32,
        f32,
        make_fake_stream(),
        options="--enable-tvm-ffi",
    )
    _COMPILED_CACHE[key] = fn
    return fn


def _select_num_threads(num_tokens: int, router_dim: int, fused_finalize: bool) -> int:
    """Empirically tuned B200 SM100 CTA thread count selector."""
    if num_tokens >= 512 and (fused_finalize or router_dim > 0):
        return 128
    return 256


def supports_cutedsl_norm(
    x_src: torch.Tensor,
    residual: torch.Tensor,
    params: list[torch.Tensor],
    out: torch.Tensor,
    residual_out: torch.Tensor,
    *,
    quant: tuple[torch.Tensor, torch.Tensor] | None = None,
    staged=None,
    router_dim: int = 0,
    fold_cols: torch.Tensor | None = None,
    fold_inv: torch.Tensor | None = None,
    fold_bias: torch.Tensor | None = None,
    down_bias: torch.Tensor | None = None,
    router_out: torch.Tensor | None = None,
    perm_idx: torch.Tensor | None = None,
    moe_w: torch.Tensor | None = None,
    inv_out: torch.Tensor | None = None,
) -> bool:
    """Return True if the CuTeDSL SM100 PDL norm handles these tensors."""
    if not (residual.is_cuda and x_src.is_cuda):
        return False
    if (
        residual.ndim != 2
        or residual.dtype != torch.float32
        or not residual.is_contiguous()
        or (residual.data_ptr() % 32) != 0
        or (residual_out.data_ptr() % 32) != 0
    ):
        return False
    hidden_size = residual.shape[1]
    if hidden_size != 2048:
        return False
    if (
        x_src.dtype != torch.bfloat16
        or x_src.stride(1) != 1
        or x_src.stride(0) % 8 != 0
        or (x_src.data_ptr() % 16) != 0
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or (out.data_ptr() % 16) != 0
    ):
        return False
    if len(params) != 5:
        return False
    x_bias, x_scale, res_bias, res_scale, weight = params
    scale_dtype = x_bias.dtype
    if scale_dtype not in (torch.bfloat16, torch.float32):
        return False
    scale_align = 32 if scale_dtype == torch.float32 else 16
    for p in (x_bias, x_scale, res_bias, res_scale):
        if (
            p.dtype != scale_dtype
            or not p.is_contiguous()
            or p.shape != (hidden_size,)
            or (p.data_ptr() % scale_align) != 0
        ):
            return False
    w_align = 32 if weight.dtype == torch.float32 else 16
    if (
        weight.dtype not in (torch.bfloat16, torch.float32)
        or not weight.is_contiguous()
        or weight.shape != (hidden_size,)
        or (weight.data_ptr() % w_align) != 0
    ):
        return False
    if router_dim not in (0, 256):
        return False
    if router_dim == 256:
        if (
            fold_cols is None
            or fold_inv is None
            or fold_bias is None
            or down_bias is None
            or router_out is None
        ):
            return False
        if (
            fold_cols.dtype != torch.bfloat16
            or fold_cols.stride(1) != 1
            or fold_cols.stride(0) % 8 != 0
            or (fold_cols.data_ptr() % 16) != 0
            or fold_inv.dtype != torch.float32
            or not fold_inv.is_contiguous()
            or fold_bias.dtype != torch.float32
            or not fold_bias.is_contiguous()
            or (fold_bias.data_ptr() % 16) != 0
            or down_bias.dtype != torch.bfloat16
            or not down_bias.is_contiguous()
            or (down_bias.data_ptr() % 16) != 0
            or router_out.dtype != torch.bfloat16
            or not router_out.is_contiguous()
            or (router_out.data_ptr() % 16) != 0
        ):
            return False
    if staged is not None:
        mx_x, mx_sf = staged.x, staged.x_sf
        if (
            mx_x.dtype != torch.float8_e4m3fn
            or mx_x.stride(1) != 1
            or mx_x.stride(0) % 8 != 0
            or (mx_x.data_ptr() % 8) != 0
            or mx_sf.dtype != torch.int32
        ):
            return False
    if quant is not None:
        out_q, out_s = quant
        if (
            out_q.dtype != torch.float8_e4m3fn
            or not out_q.is_contiguous()
            or (out_q.data_ptr() % 8) != 0
            or out_s.dtype != torch.float32
            or not out_s.is_contiguous()
            or hidden_size // out_s.shape[1] != 128
        ):
            return False
    if perm_idx is not None and (
        moe_w is None
        or perm_idx.dtype != torch.int32
        or not perm_idx.is_contiguous()
        or moe_w.dtype not in (torch.bfloat16, torch.float32)
        or not moe_w.is_contiguous()
    ):
        return False
    return inv_out is None or (
        inv_out.dtype == torch.float32 and inv_out.is_contiguous()
    )


def cutedsl_scaled_residual_rms_norm(
    x_src: torch.Tensor,
    residual: torch.Tensor,
    params: list[torch.Tensor],
    out: torch.Tensor,
    residual_out: torch.Tensor,
    eps: float,
    *,
    store_out: bool = True,
    inv_out: torch.Tensor | None = None,
    router_dim: int = 0,
    fold_cols: torch.Tensor | None = None,
    fold_inv: torch.Tensor | None = None,
    fold_bias: torch.Tensor | None = None,
    down_bias: torch.Tensor | None = None,
    router_out: torch.Tensor | None = None,
    staged=None,
    quant: tuple[torch.Tensor, torch.Tensor] | None = None,
    group_ue8m0: bool = False,
    fp8_max: float = 448.0,
    perm_idx: torch.Tensor | None = None,
    moe_w: torch.Tensor | None = None,
    use_pdl: bool | None = None,
    num_threads: int | None = None,
) -> bool:
    """Launch the TVM-FFI CuTeDSL SM100 PDL norm kernel.

    Returns False without running if CUDA graph capture is active and this
    specialization has not been compiled yet (caller falls back to Triton).
    """
    num_tokens, hidden_size = residual.shape
    if num_tokens == 0:
        return True
    if use_pdl is None:
        use_pdl = _PDL
    fused_finalize = perm_idx is not None
    has_mx = staged is not None
    if num_threads is None:
        num_threads = _select_num_threads(num_tokens, router_dim, fused_finalize)

    x_bias, x_scale, res_bias, res_scale, weight = params
    group_fp8 = 0 if quant is None else hidden_size // quant[1].shape[1]
    key = _compile_key(
        hidden_size=hidden_size,
        num_threads=num_threads,
        use_pdl=bool(use_pdl),
        store_out=store_out,
        store_inv=inv_out is not None,
        fused_finalize=fused_finalize,
        moe_w_is_f32=(
            fused_finalize and moe_w is not None and moe_w.dtype == torch.float32
        ),
        router_dim=router_dim,
        has_mx=has_mx,
        group_fp8=group_fp8,
        group_ue8m0=group_fp8 > 0 and group_ue8m0,
        scales_are_f32=x_bias.dtype == torch.float32,
        weight_is_f32=weight.dtype == torch.float32,
    )
    fn = _COMPILED_CACHE.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            return False
        fn = compile_scaled_residual_rms_norm(*key)

    mx_x = staged.x if has_mx else None
    mx_sf = staged.x_sf if has_mx else None
    fn(
        x_src.data_ptr(),
        residual.data_ptr(),
        x_bias.data_ptr(),
        x_scale.data_ptr(),
        res_bias.data_ptr(),
        res_scale.data_ptr(),
        weight.data_ptr(),
        out.data_ptr(),
        residual_out.data_ptr(),
        inv_out.data_ptr() if inv_out is not None else 0,
        fold_cols.data_ptr() if fold_cols is not None else 0,
        fold_inv.data_ptr() if fold_inv is not None else 0,
        fold_bias.data_ptr() if fold_bias is not None else 0,
        down_bias.data_ptr() if down_bias is not None else 0,
        router_out.data_ptr() if router_out is not None else 0,
        mx_x.data_ptr() if mx_x is not None else 0,
        mx_sf.data_ptr() if mx_sf is not None else 0,
        perm_idx.data_ptr() if perm_idx is not None else 0,
        moe_w.data_ptr() if moe_w is not None else 0,
        quant[0].data_ptr() if quant is not None else 0,
        quant[1].data_ptr() if quant is not None else 0,
        num_tokens,
        x_src.stride(0),
        fold_cols.stride(0) if fold_cols is not None else 0,
        mx_x.stride(0) if mx_x is not None else 0,
        mx_sf.stride(0) if mx_sf is not None else 0,
        mx_sf.stride(1) if mx_sf is not None else 0,
        eps,
        fp8_max,
        torch._C._cuda_getCurrentRawStream(residual.device.index),
    )
    return True

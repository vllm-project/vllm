# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CuTeDSL (SM100 Blackwell) fused top-1 router tail for ZAYA.

Drop-in replacement for `_router_tail_kernel` / `_router_top1` in `router.py`:
- EDA state recurrence (`x = hidden + router_states * router_states_scale`)
  and `router_hidden` writeback
- RMSNorm (`R = 256`, 1 warp per row = 32 lanes) with overlapped `is_padding`
  preload into shared memory
- 3-layer Router MLP (`fc1 + GELU -> fc2 + GELU -> out_proj`) using 512T
  (16 warps) `mma.sync.aligned.m16n8k16` + hardware 2D TMA (`SWIZZLE_128B`):
  * Stage 0 (pre-PDL-wait, 144 KiB) streams `W1a` (64 KiB) + `W1b` (64 KiB) +
    `out_w` (`[32, 256]` BF16 = 16 KiB) ahead of `griddepcontrol_wait()`
  * Zero intra-layer syncs: double-buffered `X0/X1` (`bm <= 16`) lets
    `FC1a -> FC1b -> GELU1 -> X1` and `FC2a -> FC2b -> GELU2 -> X0` run
    straight through with only 4 `sync_threads()` total across the kernel
  * Software-pipelined `ldmatrix` prefetch ahead of `mma.sync` in `FC1`/`FC2`/
    `out_proj`, with `W2a` streamed during `FC1` and `W2b` streamed during
    `FC2a` into the freed `W1a` slot
  * 8-warp Split-K=4 `out_proj` (2 warps/SMSP, 1 TMA tile per warp) writes
    bank-conflict-free 16B-padded `[m, cls, 4]` FP32 partials into freed `W1b`
  * Single-warp (1 thread per token) vectorized `ld.shared.v4.f32` reduction
    and zero-shuffle FP32 softmax + fused FMA argmax + preloaded `is_padding`
- Column-major `routing [M, 2]` output + optional `STAGE_TOPK` (`topk_idx`,
  `topk_weights`, `is_padding`, `pad_expert_id`)
- Programmatic Dependent Launch (`griddepcontrol_launch_dependents` /
  `griddepcontrol_wait`) and 100% CUDA-graph capturable pre-compiled launch.
"""

from __future__ import annotations

import ctypes
import functools
import struct
from functools import wraps

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream
from cutlass.cutlass_dsl import dsl_user_op

from vllm.models.common.ops.moe_tail_fusion.primitives import (
    make_fake_dynamic_compact_tensor,
    to_cute_dynamic,
)

from .common import _PDL
from .routing import _new_routing

ROUTER_HIDDEN = 256
MAX_CLASSES = 32
PART_ROW_STRIDE = (MAX_CLASSES + 1) * 16  # 528 B (132 words -> 0 bank conflicts)
THREADS = 512  # 16 warps (4 warps/SMSP)
_NEG_INF = -3.4028234663852886e38


def _f32_hex(val: float) -> str:
    return "0f" + struct.pack(">f", val).hex()


# Precomputed IEEE-754 float literals for Abramowitz-Stegun 7.1.26 erf / GELU & exp.
_INV_SQRT2_HEX = _f32_hex(0.7071067811865476)
_HALF_HEX = _f32_hex(0.5)
_ONE_HEX = _f32_hex(1.0)
_AS_P_HEX = _f32_hex(0.3275911)
_AS_A1_HEX = _f32_hex(0.254829592)
_AS_A2_HEX = _f32_hex(-0.284496736)
_AS_A3_HEX = _f32_hex(1.421413741)
_AS_A4_HEX = _f32_hex(-1.453152027)
_AS_A5_HEX = _f32_hex(1.061405429)
_LOG2E_HEX = _f32_hex(1.4426950408889634)
_NEG_LOG2E_HEX = _f32_hex(-1.4426950408889634)
_INV_R_HEX = _f32_hex(1.0 / ROUTER_HIDDEN)


# ---------------------------------------------------------------------------
# Inline-PTX primitives (self-contained)
# ---------------------------------------------------------------------------


def _ptx(
    assembly,
    constraints,
    operands=(),
    result=None,
    *,
    effects,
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


def _asm(result=None, *, pure=False):
    def wrap(fn):
        @dsl_user_op
        @wraps(fn)
        def op(*args, loc=None, ip=None, **kwargs):
            code, constraints, operands, *rest = fn(*args, **kwargs)
            res, fx = (*rest, pure)[:2] if rest else (result, pure)
            kinds = [c for c in constraints.split(",") if c[:1] not in ("=", "~", "")]
            values = []
            for kind, v in zip(kinds, operands):
                if hasattr(v, "toint"):
                    v = v.toint(loc=loc, ip=ip)
                    v = Int32(v) if kind == "r" else v
                values.append(v)
            return _ptx(code, constraints, values, res, effects=not fx, loc=loc, ip=ip)

        return op

    return wrap


def _bytes_of(tensor: cute.Tensor) -> cute.Pointer:
    return cute.recast_ptr(tensor.iterator, dtype=Uint8)


@_asm()
def _mbar_expect_tx(bar_ptr, tx_bytes: int):
    code = f"mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [$0], {tx_bytes};"
    return code, "r,~{memory}", (bar_ptr,)


@_asm()
def _mbar_wait_cta(bar_ptr, phase: int):
    code = (
        "{ .reg .pred p; "
        "L_WAIT: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
        f"p, [$0], {phase}, 10000000; "
        "@!p bra.uni L_WAIT; }"
    )
    return code, "r,~{memory}", (bar_ptr,)


@_asm()
def _tma_load_2d(smem_ptr, tmap_ptr, mbar_ptr, c0: int, c1: int):
    code = (
        "cp.async.bulk.tensor.2d.shared::cta.global.tile"
        f".mbarrier::complete_tx::bytes [$0], [$1, {{{c0}, {c1}}}], [$2];"
    )
    return code, "r,l,r,~{memory}", (smem_ptr, Int64(tmap_ptr), mbar_ptr)


@_asm((Uint32, Uint32, Uint32, Uint32))
def _ldmatrix_x4(smem_ptr):
    return (
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {$0,$1,$2,$3},[$4];",
        "=r,=r,=r,=r,r",
        (smem_ptr,),
    )


@_asm((Uint32, Uint32))
def _ldmatrix_x2(smem_ptr):
    return (
        "ldmatrix.sync.aligned.x2.m8n8.shared.b16 {$0,$1},[$2];",
        "=r,=r,r",
        (smem_ptr,),
    )


@_asm((Float32, Float32, Float32, Float32), pure=True)
def _mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3):
    return (
        (
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{$0,$1,$2,$3},{$4,$5,$6,$7},{$8,$9},{$10,$11,$12,$13};"
        ),
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        (
            Uint32(a0),
            Uint32(a1),
            Uint32(a2),
            Uint32(a3),
            Uint32(b0),
            Uint32(b1),
            Float32(c0),
            Float32(c1),
            Float32(c2),
            Float32(c3),
        ),
    )


@_asm((Uint32, Uint32, Uint32, Uint32))
def _load_gmem_u32x4(gmem_ptr, *, nc=False):
    op = "ld.global.nc.v4.b32" if nc else "ld.global.cg.v4.b32"
    return f"{op} {{$0,$1,$2,$3}},[$4];", "=r,=r,=r,=r,l", (gmem_ptr,)


@_asm((Float32, Float32, Float32, Float32))
def _load_gmem_f32x4_nc(gmem_ptr):
    return "ld.global.nc.v4.f32 {$0,$1,$2,$3},[$4];", "=f,=f,=f,=f,l", (gmem_ptr,)


@_asm(Float32, pure=True)
def _load_gmem_bf16_as_f32_nc(gmem_ptr):
    return (
        "{ .reg .b16 h; ld.global.nc.b16 h,[$1]; cvt.f32.bf16 $0,h; }",
        "=f,l",
        (gmem_ptr,),
    )


@_asm(Float32, pure=True)
def _load_gmem_f32_nc(gmem_ptr):
    return "ld.global.nc.f32 $0,[$1];", "=f,l", (gmem_ptr,)


@_asm(Uint32)
def _load_gmem_u8(gmem_ptr):
    return (
        "{ .reg .u8 b; ld.global.cg.u8 b,[$1]; cvt.u32.u8 $0,b; }",
        "=r,l",
        (gmem_ptr,),
    )


@_asm()
def _store_gmem_u32x4(gmem_ptr, w0, w1, w2, w3):
    return (
        "st.global.v4.b32 [$0],{$1,$2,$3,$4};",
        "l,r,r,r,r,~{memory}",
        (gmem_ptr, Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3)),
    )


@_asm()
def _store_gmem_f32(gmem_ptr, val):
    return "st.global.f32 [$0],$1;", "l,f,~{memory}", (gmem_ptr, Float32(val))


@_asm()
def _store_gmem_i32(gmem_ptr, val):
    return "st.global.s32 [$0],$1;", "l,r,~{memory}", (gmem_ptr, Int32(val))


@_asm()
def _store_gmem_i64(gmem_ptr, val):
    return "st.global.s64 [$0],$1;", "l,l,~{memory}", (gmem_ptr, Int64(val))


@_asm()
def _store_gmem_bf16(gmem_ptr, val):
    return (
        "{ .reg .b16 h; cvt.rn.bf16.f32 h,$1; st.global.b16 [$0],h; }",
        "l,f,~{memory}",
        (gmem_ptr, Float32(val)),
    )


@_asm()
def _store_smem_u32x4(smem_ptr, w0, w1, w2, w3):
    return (
        "st.shared.v4.b32 [$0],{$1,$2,$3,$4};",
        "r,r,r,r,r,~{memory}",
        (smem_ptr, Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3)),
    )


@_asm()
def _store_smem_u32(smem_ptr, w):
    return "st.shared.b32 [$0],$1;", "r,r,~{memory}", (smem_ptr, Uint32(w))


@_asm(Uint32)
def _load_smem_u32(smem_ptr):
    return "ld.shared.u32 $0,[$1];", "=r,r", (smem_ptr,)


@_asm()
def _store_smem_f32(smem_ptr, val):
    return "st.shared.f32 [$0],$1;", "r,f,~{memory}", (smem_ptr, Float32(val))


@_asm(Float32)
def _load_smem_f32(smem_ptr):
    return "ld.shared.f32 $0,[$1];", "=f,r", (smem_ptr,)


@_asm((Float32, Float32, Float32, Float32))
def _load_smem_f32x4(smem_ptr):
    return "ld.shared.v4.f32 {$0,$1,$2,$3},[$4];", "=f,=f,=f,=f,r", (smem_ptr,)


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
def _exp_fast(x):
    code = (
        f"{{ .reg .f32 z; mul.rn.f32 z, $1, {_LOG2E_HEX}; ex2.approx.ftz.f32 $0, z; }}"
    )
    return code, "=f,f", (Float32(x),)


@_asm(Float32, pure=True)
def _rcp_fast(x):
    return "rcp.approx.ftz.f32 $0, $1;", "=f,f", (Float32(x),)


@_asm(Float32, pure=True)
def _rsqrt_rms(sum_sq, eps):
    code = (
        "{ .reg .f32 m; "
        f"fma.rn.f32 m, $1, {_INV_R_HEX}, $2; "
        "rsqrt.approx.ftz.f32 $0, m; }"
    )
    return code, "=f,f,f", (Float32(sum_sq), Float32(eps))


@_asm(Float32, pure=True)
def _gelu_f32(x):
    """Exact-form GELU: 0.5 * x * (1 + erf(x / sqrt(2))) via Abramowitz-Stegun 7.1.26.

    Max error < 3e-7 in FP32, orders of magnitude below the subsequent BF16 cast.
    """
    code = (
        "{\n"
        ".reg .f32 u, ax, d, t, p, ex, erf_abs, erf_val, h;\n"
        f"mul.rn.f32 u, $1, {_INV_SQRT2_HEX};\n"
        "abs.f32 ax, u;\n"
        f"fma.rn.f32 d, ax, {_AS_P_HEX}, {_ONE_HEX};\n"
        "rcp.approx.ftz.f32 t, d;\n"
        f"fma.rn.f32 p, t, {_AS_A5_HEX}, {_AS_A4_HEX};\n"
        f"fma.rn.f32 p, t, p, {_AS_A3_HEX};\n"
        f"fma.rn.f32 p, t, p, {_AS_A2_HEX};\n"
        f"fma.rn.f32 p, t, p, {_AS_A1_HEX};\n"
        "mul.rn.f32 p, p, t;\n"
        "mul.rn.f32 ex, ax, ax;\n"
        f"mul.rn.f32 ex, ex, {_NEG_LOG2E_HEX};\n"
        "ex2.approx.ftz.f32 ex, ex;\n"
        "neg.f32 p, p;\n"
        f"fma.rn.f32 erf_abs, p, ex, {_ONE_HEX};\n"
        "copysign.f32 erf_val, u, erf_abs;\n"
        f"add.rn.f32 erf_val, erf_val, {_ONE_HEX};\n"
        f"mul.rn.f32 h, $1, {_HALF_HEX};\n"
        "mul.rn.f32 $0, h, erf_val;\n"
        "}"
    )
    return code, "=f,f", (Float32(x),)


# ---------------------------------------------------------------------------
# SM100 512T 2D-TMA + mma.sync + Split-K=4 out_proj + 0-Shuffle Softmax
# ---------------------------------------------------------------------------


class ZayaRouterTailTmaMmaKernel:
    """512T 2D-TMA + `mma.sync.m16n8k16` + Split-K=4 `out_proj` router tail."""

    def __init__(
        self,
        block_m: int,
        num_classes: int,
        use_eda: bool,
        stage_topk: bool,
        has_padding: bool,
        idx_is_i64: bool,
        w_is_f32: bool,
        scale_is_f32: bool,
        norm_is_f32: bool,
        use_pdl: bool,
    ):
        assert block_m in (8, 16, 32)
        assert 1 <= num_classes <= MAX_CLASSES
        self.block_m = block_m
        self.m_groups8 = block_m // 8
        self.m_groups16 = max(1, block_m // 16)
        self.num_classes = num_classes
        self.use_eda = use_eda
        self.stage_topk = stage_topk
        self.has_padding = has_padding
        self.idx_is_i64 = idx_is_i64
        self.w_is_f32 = w_is_f32
        self.scale_is_f32 = scale_is_f32
        self.norm_is_f32 = norm_is_f32
        self.use_pdl = use_pdl

        # Shared memory layout (all <= 227 KiB, TMA slots 1024B-aligned):
        #   off_w1a   =   0 KiB (64 KiB: W1 K=0..127 -> reused for W2b K=128..255)
        #   off_w1b   =  64 KiB (64 KiB: W1 K=128..255 -> reused for out_proj partials)
        #   off_w2a   = 128 KiB (64 KiB: W2 K=0..127, launched after Sync 1)
        #   off_out_w = 192 KiB (16 KiB: out_w [32, 256] BF16, launched in Stage 0)
        #   off_x0    = 208 KiB (bm * 512 B)
        #   off_x1    = off_x0 + bm * 512 B (double-buffered for bm <= 16)
        self.double_buf_x = block_m <= 16
        self.x_buf_bytes = 4 * block_m * 128
        self.off_w1a = 0
        self.off_w1b = 65536
        self.off_w2a = 131072
        self.off_out_w = 196608
        self.off_x0 = self.off_out_w + 16384  # 208 KiB
        self.off_x1 = self.off_x0 + (self.x_buf_bytes if self.double_buf_x else 0)
        self.off_pad = self.off_x1 + self.x_buf_bytes
        self.off_bias = self.off_pad + block_m * 4
        self.off_bars = (self.off_bias + MAX_CLASSES * 4 + 15) // 16 * 16
        raw_bytes = self.off_bars + 48  # 5 x 8 B mbarriers + pad
        self.smem_bytes = (raw_bytes + 1023) // 1024 * 1024
        assert self.smem_bytes <= 227 * 1024

    @cute.jit
    def __call__(
        self,
        hidden: cute.Tensor,
        states: cute.Tensor,
        states_scale: cute.Tensor,
        norm_w: cute.Tensor,
        fc1_b: cute.Tensor,
        fc2_b: cute.Tensor,
        biases: cute.Tensor,
        routing: cute.Tensor,
        router_hidden: cute.Tensor,
        topk_idx: cute.Tensor,
        topk_weights: cute.Tensor,
        is_padding: cute.Tensor,
        tmaps_ptr: Int64,
        num_tokens: Int32,
        eps: Float32,
        idx_stride: Int32,
        w_stride: Int32,
        pad_stride: Int32,
        pad_expert_id: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = (num_tokens + Int32(self.block_m - 1)) // Int32(self.block_m)
        self.kernel(
            hidden,
            states,
            states_scale,
            norm_w,
            fc1_b,
            fc2_b,
            biases,
            routing,
            router_hidden,
            topk_idx,
            topk_weights,
            is_padding,
            tmaps_ptr,
            num_tokens,
            eps,
            idx_stride,
            w_stride,
            pad_stride,
            pad_expert_id,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _mma_half_k(
        self,
        acc,
        w_half_base: cute.Pointer,
        x_src_base: cute.Pointer,
        kc_offset: cutlass.Constexpr[int],
        strip: Int32,
        r_ld: Int32,
        r_swz: Int32,
        lane_hi: Int32,
        m_lane: Int32,
        g_b_hi: Int32,
    ):
        """Accumulate 8 K16 steps (`K = kc_offset*64 .. +127`) with prefetch."""
        bm128: cutlass.Constexpr[int] = self.block_m * 128
        w_strip_base = w_half_base + strip * Int32(32768) + (r_ld << Int32(7))

        if cutlass.const_expr(self.m_groups8 == 1):
            a0, a1, a2, a3 = _ldmatrix_x4(
                w_strip_base + ((lane_hi ^ r_swz) << Int32(4))
            )
            b0, b1 = _ldmatrix_x2(
                x_src_base
                + Int32(kc_offset * bm128)
                + (m_lane << Int32(7))
                + ((g_b_hi ^ m_lane) << Int32(4))
            )
            c0, c1, c2, c3 = acc[0], acc[1], acc[2], acc[3]
            for step in cutlass.range_constexpr(7):
                nxt = step + 1
                kc_rel: cutlass.Constexpr[int] = nxt // 4
                k_sub: cutlass.Constexpr[int] = nxt % 4
                g_a = Int32(k_sub * 2) + lane_hi
                na0, na1, na2, na3 = _ldmatrix_x4(
                    w_strip_base + Int32(kc_rel * 16384) + ((g_a ^ r_swz) << Int32(4))
                )
                g_b = Int32(k_sub * 2) + g_b_hi
                nb0, nb1 = _ldmatrix_x2(
                    x_src_base
                    + Int32((kc_offset + kc_rel) * bm128)
                    + (m_lane << Int32(7))
                    + ((g_b ^ m_lane) << Int32(4))
                )
                c0, c1, c2, c3 = _mma_m16n8k16_bf16(
                    a0, a1, a2, a3, b0, b1, c0, c1, c2, c3
                )
                a0, a1, a2, a3 = na0, na1, na2, na3
                b0, b1 = nb0, nb1
            c0, c1, c2, c3 = _mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)
            acc[0], acc[1], acc[2], acc[3] = c0, c1, c2, c3
        else:
            for kc_rel in cutlass.range_constexpr(2):
                w_tile = w_strip_base + Int32(kc_rel * 16384)
                x_kc = x_src_base + Int32((kc_offset + kc_rel) * bm128)
                for k_sub in cutlass.range_constexpr(4):
                    g_a = Int32(k_sub * 2) + lane_hi
                    a0, a1, a2, a3 = _ldmatrix_x4(w_tile + ((g_a ^ r_swz) << Int32(4)))
                    g_b = Int32(k_sub * 2) + g_b_hi
                    for mg in cutlass.range_constexpr(self.m_groups8):
                        m_ld = Int32(mg * 8) + m_lane
                        b0, b1 = _ldmatrix_x2(
                            x_kc + (m_ld << Int32(7)) + ((g_b ^ m_lane) << Int32(4))
                        )
                        d0, d1, d2, d3 = _mma_m16n8k16_bf16(
                            a0,
                            a1,
                            a2,
                            a3,
                            b0,
                            b1,
                            acc[mg * 4 + 0],
                            acc[mg * 4 + 1],
                            acc[mg * 4 + 2],
                            acc[mg * 4 + 3],
                        )
                        acc[mg * 4 + 0] = d0
                        acc[mg * 4 + 1] = d1
                        acc[mg * 4 + 2] = d2
                        acc[mg * 4 + 3] = d3

    @cute.jit
    def _gelu_store_mma(
        self,
        acc,
        b_lo: Float32,
        b_hi: Float32,
        x_dst_base: cute.Pointer,
        warp: Int32,
        group_id: Int32,
        tid_in_group: Int32,
    ):
        """Apply bias + exact GELU and write BF16x2 with 128B swizzle to `x_dst`."""
        even_g = (group_id & Int32(1)) == Int32(0)
        ch_pair = (warp << Int32(4)) + (group_id & Int32(6))
        kc = ch_pair >> Int32(6)
        col64 = ch_pair & Int32(63)
        c8_0 = col64 >> Int32(3)
        c8_1 = c8_0 | Int32(1)
        sub_bytes = (col64 & Int32(7)) << Int32(1)
        x_kc_dst = x_dst_base + kc * Int32(self.block_m * 128) + sub_bytes
        m_off = (tid_in_group << Int32(1)) + (Int32(0) if even_g else Int32(1))
        m_swz = m_off & Int32(7)
        swz0 = (c8_0 ^ m_swz) << Int32(4)
        swz1 = (c8_1 ^ m_swz) << Int32(4)

        for mg in cutlass.range_constexpr(self.m_groups8):
            g0 = _gelu_f32(acc[mg * 4 + 0] + b_lo)
            g1 = _gelu_f32(acc[mg * 4 + 1] + b_lo)
            g2 = _gelu_f32(acc[mg * 4 + 2] + b_hi)
            g3 = _gelu_f32(acc[mg * 4 + 3] + b_hi)

            send0 = g1 if even_g else g0
            peer0 = cute.arch.shuffle_sync_bfly(send0, offset=4)
            p0 = g0 if even_g else peer0
            p1 = peer0 if even_g else g1

            send1 = g3 if even_g else g2
            peer1 = cute.arch.shuffle_sync_bfly(send1, offset=4)
            q0 = g2 if even_g else peer1
            q1 = peer1 if even_g else g3

            m = Int32(mg * 8) + m_off
            row_dst = x_kc_dst + (m << Int32(7))
            _store_smem_u32(row_dst + swz0, _pack_bf16x2(p0, p1))
            _store_smem_u32(row_dst + swz1, _pack_bf16x2(q0, q1))

    @cute.kernel
    def kernel(
        self,
        hidden: cute.Tensor,
        states: cute.Tensor,
        states_scale: cute.Tensor,
        norm_w: cute.Tensor,
        fc1_b: cute.Tensor,
        fc2_b: cute.Tensor,
        biases: cute.Tensor,
        routing: cute.Tensor,
        router_hidden: cute.Tensor,
        topk_idx: cute.Tensor,
        topk_weights: cute.Tensor,
        is_padding: cute.Tensor,
        tmaps_ptr: Int64,
        num_tokens: Int32,
        eps: Float32,
        idx_stride: Int32,
        w_stride: Int32,
        pad_stride: Int32,
        pad_expert_id: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        smem = cutlass.memory.SmemAllocator().allocate_tensor(
            Uint8, cute.make_layout((self.smem_bytes,)), 1024
        )
        sm_base = smem.iterator

        bar_w1a = cute.recast_ptr(sm_base + self.off_bars, dtype=Uint64)
        bar_w1b = cute.recast_ptr(sm_base + (self.off_bars + 8), dtype=Uint64)
        bar_w2a = cute.recast_ptr(sm_base + (self.off_bars + 16), dtype=Uint64)
        bar_w2b = cute.recast_ptr(sm_base + (self.off_bars + 24), dtype=Uint64)
        bar_out = cute.recast_ptr(sm_base + (self.off_bars + 32), dtype=Uint64)

        tmap_fc1 = tmaps_ptr
        tmap_fc2 = tmaps_ptr + Int64(128)
        tmap_out = tmaps_ptr + Int64(256)

        # ------------------------------------------------------------------
        # Stage 0 (pre-PDL-wait): lean 144 KiB 2D TMA (W1a + W1b + out_w)
        # ------------------------------------------------------------------
        if tid == Int32(0):
            cute.arch.mbarrier_init(bar_w1a, 1)
            cute.arch.mbarrier_init(bar_w1b, 1)
            cute.arch.mbarrier_init(bar_w2a, 1)
            cute.arch.mbarrier_init(bar_w2b, 1)
            cute.arch.mbarrier_init(bar_out, 1)
            cute.arch.mbarrier_init_fence()

            # W1a (K=0..127, 64 KiB) FIRST so FC1a starts with near-zero wait
            _mbar_expect_tx(bar_w1a, 65536)
            _tma_load_2d(sm_base + self.off_w1a, tmap_fc1, bar_w1a, 0, 0)
            _tma_load_2d(sm_base + (self.off_w1a + 16384), tmap_fc1, bar_w1a, 64, 0)
            _tma_load_2d(sm_base + (self.off_w1a + 32768), tmap_fc1, bar_w1a, 0, 128)
            _tma_load_2d(sm_base + (self.off_w1a + 49152), tmap_fc1, bar_w1a, 64, 128)

            # W1b (K=128..255, 64 KiB)
            _mbar_expect_tx(bar_w1b, 65536)
            _tma_load_2d(sm_base + self.off_w1b, tmap_fc1, bar_w1b, 128, 0)
            _tma_load_2d(sm_base + (self.off_w1b + 16384), tmap_fc1, bar_w1b, 192, 0)
            _tma_load_2d(sm_base + (self.off_w1b + 32768), tmap_fc1, bar_w1b, 128, 128)
            _tma_load_2d(sm_base + (self.off_w1b + 49152), tmap_fc1, bar_w1b, 192, 128)

            # out_w ([32, 256] BF16 = 4 x 4 KiB = 16 KiB)
            _mbar_expect_tx(bar_out, 16384)
            for kc in cutlass.range_constexpr(4):
                _tma_load_2d(
                    sm_base + (self.off_out_w + kc * 4096),
                    tmap_out,
                    bar_out,
                    kc * 64,
                    0,
                )

        # Preload balancing biases into SMEM (for 1-thread-per-token softmax)
        if tid < Int32(self.num_classes):
            bv = _load_gmem_f32_nc(_bytes_of(biases) + Int64(tid << Int32(2)))
            _store_smem_f32(sm_base + self.off_bias + (tid << Int32(2)), bv)

        # Preload MLP biases into registers
        group_id = lane >> Int32(2)
        tid_in_group = lane & Int32(3)
        ch_lo = (warp << Int32(4)) + group_id
        ch_hi = ch_lo + Int32(8)
        b1_lo = _load_gmem_bf16_as_f32_nc(_bytes_of(fc1_b) + Int64(ch_lo << Int32(1)))
        b1_hi = _load_gmem_bf16_as_f32_nc(_bytes_of(fc1_b) + Int64(ch_hi << Int32(1)))
        b2_lo = _load_gmem_bf16_as_f32_nc(_bytes_of(fc2_b) + Int64(ch_lo << Int32(1)))
        b2_hi = _load_gmem_bf16_as_f32_nc(_bytes_of(fc2_b) + Int64(ch_hi << Int32(1)))

        norm_v = cute.make_rmem_tensor((8,), Float32)
        scale_v = cute.make_rmem_tensor((8,), Float32)
        if cutlass.const_expr(self.block_m >= 16) or warp < Int32(8):
            norm_ptr = _bytes_of(norm_w)
            if cutlass.const_expr(self.norm_is_f32):
                base_off = Int64(lane) * Int64(32)
                f0, f1, f2, f3 = _load_gmem_f32x4_nc(norm_ptr + base_off)
                f4, f5, f6, f7 = _load_gmem_f32x4_nc(norm_ptr + base_off + Int64(16))
                norm_v[0], norm_v[1], norm_v[2], norm_v[3] = f0, f1, f2, f3
                norm_v[4], norm_v[5], norm_v[6], norm_v[7] = f4, f5, f6, f7
            else:
                base_off = Int64(lane) * Int64(16)
                w0, w1, w2, w3 = _load_gmem_u32x4(norm_ptr + base_off, nc=True)
                for k, ww in enumerate((w0, w1, w2, w3)):
                    lo, hi = _unpack_bf16x2(ww)
                    norm_v[k * 2 + 0], norm_v[k * 2 + 1] = lo, hi

            if cutlass.const_expr(self.use_eda):
                scale_ptr = _bytes_of(states_scale)
                if cutlass.const_expr(self.scale_is_f32):
                    base_off = Int64(lane) * Int64(32)
                    f0, f1, f2, f3 = _load_gmem_f32x4_nc(scale_ptr + base_off)
                    f4, f5, f6, f7 = _load_gmem_f32x4_nc(
                        scale_ptr + base_off + Int64(16)
                    )
                    scale_v[0], scale_v[1], scale_v[2], scale_v[3] = f0, f1, f2, f3
                    scale_v[4], scale_v[5], scale_v[6], scale_v[7] = f4, f5, f6, f7
                else:
                    base_off = Int64(lane) * Int64(16)
                    w0, w1, w2, w3 = _load_gmem_u32x4(scale_ptr + base_off, nc=True)
                    for k, ww in enumerate((w0, w1, w2, w3)):
                        lo, hi = _unpack_bf16x2(ww)
                        scale_v[k * 2 + 0], scale_v[k * 2 + 1] = lo, hi

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        # ------------------------------------------------------------------
        # Stage 1: Prologue (up to 16 warps -> EDA + RMSNorm + pad preload)
        # ------------------------------------------------------------------
        row_base = cta * Int32(self.block_m)
        kc_p = lane >> Int32(3)
        c8_p = lane & Int32(7)
        hidden_ptr = _bytes_of(hidden)
        states_ptr = _bytes_of(states)
        rh_ptr = _bytes_of(router_hidden)
        x0_base = sm_base + self.off_x0
        x1_base = sm_base + self.off_x1
        x_base_p = x0_base + kc_p * Int32(self.block_m * 128)
        col_g_off = Int64(lane) * Int64(16)

        for mg in cutlass.range_constexpr(self.m_groups16):
            m_smem = Int32(mg * 16) + warp
            if m_smem < Int32(self.block_m):
                m_glob = row_base + m_smem
                xv = cute.make_rmem_tensor((8,), Float32)
                sq = Float32(0.0)
                pad_v = Uint32(0)
                if m_glob < num_tokens:
                    row_g_off = Int64(m_glob) * Int64(512) + col_g_off
                    h0, h1, h2, h3 = _load_gmem_u32x4(hidden_ptr + row_g_off)
                    if cutlass.const_expr(self.stage_topk and self.has_padding):  # noqa: SIM102
                        if lane == Int32(0):
                            pad_v = _load_gmem_u8(
                                _bytes_of(is_padding)
                                + Int64(m_glob) * Int64(pad_stride)
                            )
                    hw = (h0, h1, h2, h3)
                    if cutlass.const_expr(self.use_eda):
                        s0, s1, s2, s3 = _load_gmem_u32x4(states_ptr + row_g_off)
                        sw = (s0, s1, s2, s3)
                        for k in cutlass.range_constexpr(4):
                            hl, hh = _unpack_bf16x2(hw[k])
                            sl, sh = _unpack_bf16x2(sw[k])
                            v0 = _fma(sl, scale_v[k * 2 + 0], hl)
                            v1 = _fma(sh, scale_v[k * 2 + 1], hh)
                            xv[k * 2 + 0], xv[k * 2 + 1] = v0, v1
                            sq = _fma(v0, v0, sq)
                            sq = _fma(v1, v1, sq)
                    else:
                        for k in cutlass.range_constexpr(4):
                            v0, v1 = _unpack_bf16x2(hw[k])
                            xv[k * 2 + 0], xv[k * 2 + 1] = v0, v1
                            sq = _fma(v0, v0, sq)
                            sq = _fma(v1, v1, sq)
                    _store_gmem_u32x4(
                        rh_ptr + row_g_off,
                        _pack_bf16x2(xv[0], xv[1]),
                        _pack_bf16x2(xv[2], xv[3]),
                        _pack_bf16x2(xv[4], xv[5]),
                        _pack_bf16x2(xv[6], xv[7]),
                    )
                    if cutlass.const_expr(self.stage_topk and self.has_padding):  # noqa: SIM102
                        if lane == Int32(0):
                            _store_smem_u32(
                                sm_base + self.off_pad + (m_smem << Int32(2)),
                                pad_v,
                            )
                else:
                    for k in cutlass.range_constexpr(8):
                        xv[k] = Float32(0.0)

                sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=16)
                sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=8)
                sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=4)
                sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=2)
                sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=1)
                inv = _rsqrt_rms(sq, eps)

                for k in cutlass.range_constexpr(8):
                    xv[k] = xv[k] * inv * norm_v[k]

                m_swz = m_smem & Int32(7)
                _store_smem_u32x4(
                    x_base_p + (m_smem << Int32(7)) + ((c8_p ^ m_swz) << Int32(4)),
                    _pack_bf16x2(xv[0], xv[1]),
                    _pack_bf16x2(xv[2], xv[3]),
                    _pack_bf16x2(xv[4], xv[5]),
                    _pack_bf16x2(xv[6], xv[7]),
                )

        # ------------------------------------------------------------------
        # Stage 2: FC1a -> FC1b -> GELU1 -> X1 (W2a streams in parallel)
        # ------------------------------------------------------------------
        cute.arch.sync_threads()  # Sync 1: X0 + biases + mbar_init visible

        # Stream W2a (64 KiB) into off_w2a overlapped with FC1
        if tid == Int32(0):
            _mbar_expect_tx(bar_w2a, 65536)
            _tma_load_2d(sm_base + self.off_w2a, tmap_fc2, bar_w2a, 0, 0)
            _tma_load_2d(sm_base + (self.off_w2a + 16384), tmap_fc2, bar_w2a, 64, 0)
            _tma_load_2d(sm_base + (self.off_w2a + 32768), tmap_fc2, bar_w2a, 0, 128)
            _tma_load_2d(sm_base + (self.off_w2a + 49152), tmap_fc2, bar_w2a, 64, 128)

        strip = warp >> Int32(3)
        r_ld = ((warp & Int32(7)) << Int32(4)) + (lane & Int32(15))
        r_swz = r_ld & Int32(7)
        lane_hi = lane >> Int32(4)
        m_lane = lane & Int32(7)
        g_b_hi = (lane >> Int32(3)) & Int32(1)

        acc1 = cute.make_rmem_tensor((self.m_groups8 * 4,), Float32)
        for i in cutlass.range_constexpr(self.m_groups8 * 4):
            acc1[i] = Float32(0.0)

        _mbar_wait_cta(bar_w1a, 0)
        self._mma_half_k(
            acc1,
            sm_base + self.off_w1a,
            x0_base,
            0,
            strip,
            r_ld,
            r_swz,
            lane_hi,
            m_lane,
            g_b_hi,
        )

        _mbar_wait_cta(bar_w1b, 0)
        self._mma_half_k(
            acc1,
            sm_base + self.off_w1b,
            x0_base,
            2,
            strip,
            r_ld,
            r_swz,
            lane_hi,
            m_lane,
            g_b_hi,
        )

        if cutlass.const_expr(not self.double_buf_x):
            cute.arch.sync_threads()
        self._gelu_store_mma(acc1, b1_lo, b1_hi, x1_base, warp, group_id, tid_in_group)

        cute.arch.sync_threads()  # Sync 2: X1 visible & W1a/W1b free

        # Stream W2b (64 KiB) into freed W1a slot overlapped with FC2a
        if tid == Int32(0):
            _mbar_expect_tx(bar_w2b, 65536)
            _tma_load_2d(sm_base + self.off_w1a, tmap_fc2, bar_w2b, 128, 0)
            _tma_load_2d(sm_base + (self.off_w1a + 16384), tmap_fc2, bar_w2b, 192, 0)
            _tma_load_2d(sm_base + (self.off_w1a + 32768), tmap_fc2, bar_w2b, 128, 128)
            _tma_load_2d(sm_base + (self.off_w1a + 49152), tmap_fc2, bar_w2b, 192, 128)

        # ------------------------------------------------------------------
        # Stage 3: FC2a (W2a) -> FC2b (W2b) -> GELU2 -> X0
        # ------------------------------------------------------------------
        acc2 = cute.make_rmem_tensor((self.m_groups8 * 4,), Float32)
        for i in cutlass.range_constexpr(self.m_groups8 * 4):
            acc2[i] = Float32(0.0)

        _mbar_wait_cta(bar_w2a, 0)
        self._mma_half_k(
            acc2,
            sm_base + self.off_w2a,
            x1_base,
            0,
            strip,
            r_ld,
            r_swz,
            lane_hi,
            m_lane,
            g_b_hi,
        )

        _mbar_wait_cta(bar_w2b, 0)
        self._mma_half_k(
            acc2,
            sm_base + self.off_w1a,
            x1_base,
            2,
            strip,
            r_ld,
            r_swz,
            lane_hi,
            m_lane,
            g_b_hi,
        )

        if cutlass.const_expr(not self.double_buf_x):
            cute.arch.sync_threads()
        self._gelu_store_mma(acc2, b2_lo, b2_hi, x0_base, warp, group_id, tid_in_group)

        cute.arch.sync_threads()  # Sync 3: X0 visible

        # ------------------------------------------------------------------
        # Stage 4: 8-Warp Split-K=4 out_proj + 1-Thread-Per-Token Softmax
        # ------------------------------------------------------------------
        if warp < Int32(8):
            _mbar_wait_cta(bar_out, 0)
            out_tile = warp >> Int32(2)  # 0 (cls 0..15) or 1 (cls 16..31)
            sk = warp & Int32(3)  # 0..3 == kc_o!
            r_out = (out_tile << Int32(4)) + (lane & Int32(15))
            r_out_swz = r_out & Int32(7)
            out_w_tile = (
                sm_base + self.off_out_w + sk * Int32(4096) + (r_out << Int32(7))
            )
            x_out_kc = x0_base + sk * Int32(self.block_m * 128)

            acc_o = cute.make_rmem_tensor((self.m_groups8 * 4,), Float32)
            for i in cutlass.range_constexpr(self.m_groups8 * 4):
                acc_o[i] = Float32(0.0)

            if cutlass.const_expr(self.m_groups8 == 1):
                a0, a1, a2, a3 = _ldmatrix_x4(
                    out_w_tile + ((lane_hi ^ r_out_swz) << Int32(4))
                )
                b0, b1 = _ldmatrix_x2(
                    x_out_kc + (m_lane << Int32(7)) + ((g_b_hi ^ m_lane) << Int32(4))
                )
                c0 = Float32(0.0)
                c1 = Float32(0.0)
                c2 = Float32(0.0)
                c3 = Float32(0.0)
                for step in cutlass.range_constexpr(3):
                    nxt: cutlass.Constexpr[int] = step + 1
                    g_a = Int32(nxt * 2) + lane_hi
                    na0, na1, na2, na3 = _ldmatrix_x4(
                        out_w_tile + ((g_a ^ r_out_swz) << Int32(4))
                    )
                    g_b = Int32(nxt * 2) + g_b_hi
                    nb0, nb1 = _ldmatrix_x2(
                        x_out_kc + (m_lane << Int32(7)) + ((g_b ^ m_lane) << Int32(4))
                    )
                    c0, c1, c2, c3 = _mma_m16n8k16_bf16(
                        a0, a1, a2, a3, b0, b1, c0, c1, c2, c3
                    )
                    a0, a1, a2, a3 = na0, na1, na2, na3
                    b0, b1 = nb0, nb1
                c0, c1, c2, c3 = _mma_m16n8k16_bf16(
                    a0, a1, a2, a3, b0, b1, c0, c1, c2, c3
                )
                acc_o[0], acc_o[1], acc_o[2], acc_o[3] = c0, c1, c2, c3
            else:
                for k_sub in cutlass.range_constexpr(4):
                    g_a = Int32(k_sub * 2) + lane_hi
                    a0, a1, a2, a3 = _ldmatrix_x4(
                        out_w_tile + ((g_a ^ r_out_swz) << Int32(4))
                    )
                    g_b = Int32(k_sub * 2) + g_b_hi
                    for mg in cutlass.range_constexpr(self.m_groups8):
                        m_ld = Int32(mg * 8) + m_lane
                        b0, b1 = _ldmatrix_x2(
                            x_out_kc + (m_ld << Int32(7)) + ((g_b ^ m_lane) << Int32(4))
                        )
                        d0, d1, d2, d3 = _mma_m16n8k16_bf16(
                            a0,
                            a1,
                            a2,
                            a3,
                            b0,
                            b1,
                            acc_o[mg * 4 + 0],
                            acc_o[mg * 4 + 1],
                            acc_o[mg * 4 + 2],
                            acc_o[mg * 4 + 3],
                        )
                        acc_o[mg * 4 + 0] = d0
                        acc_o[mg * 4 + 1] = d1
                        acc_o[mg * 4 + 2] = d2
                        acc_o[mg * 4 + 3] = d3

            # Store Split-K=4 partials into freed W1b: [m, cls, 4] FP32 (528B/row)
            part_base = sm_base + self.off_w1b + (sk << Int32(2))
            cls0 = (out_tile << Int32(4)) + group_id
            cls1 = cls0 + Int32(8)
            m_sub0 = tid_in_group << Int32(1)
            m_sub1 = m_sub0 + Int32(1)
            for mg in cutlass.range_constexpr(self.m_groups8):
                m0 = Int32(mg * 8) + m_sub0
                m1 = Int32(mg * 8) + m_sub1
                if cls0 < Int32(self.num_classes):
                    _store_smem_f32(
                        part_base + m0 * Int32(PART_ROW_STRIDE) + (cls0 << Int32(4)),
                        acc_o[mg * 4 + 0],
                    )
                    _store_smem_f32(
                        part_base + m1 * Int32(PART_ROW_STRIDE) + (cls0 << Int32(4)),
                        acc_o[mg * 4 + 1],
                    )
                if cls1 < Int32(self.num_classes):
                    _store_smem_f32(
                        part_base + m0 * Int32(PART_ROW_STRIDE) + (cls1 << Int32(4)),
                        acc_o[mg * 4 + 2],
                    )
                    _store_smem_f32(
                        part_base + m1 * Int32(PART_ROW_STRIDE) + (cls1 << Int32(4)),
                        acc_o[mg * 4 + 3],
                    )

        cute.arch.sync_threads()  # Sync 4: Split-K partials visible

        # Single-warp (1 thread per token, 0 shuffles) vectorized v4 reduce + softmax
        if tid < Int32(self.block_m):
            m_glob = row_base + tid
            if m_glob < num_tokens:
                row_part = sm_base + self.off_w1b + tid * Int32(PART_ROW_STRIDE)
                lg = cute.make_rmem_tensor((self.num_classes,), Float32)
                max_val = Float32(_NEG_INF)
                for c in cutlass.range_constexpr(self.num_classes):
                    p0, p1, p2, p3 = _load_smem_f32x4(row_part + Int32(c * 16))
                    v = (p0 + p1) + (p2 + p3)
                    lg[c] = v
                    max_val = _fmax(max_val, v)

                sum_e = Float32(0.0)
                ex = cute.make_rmem_tensor((self.num_classes,), Float32)
                for c in cutlass.range_constexpr(self.num_classes):
                    e = _exp_fast(lg[c] - max_val)
                    ex[c] = e
                    sum_e = sum_e + e

                best_val = Float32(_NEG_INF)
                best_ex = Float32(0.0)
                best_idx = Int32(0)
                bias_base = sm_base + self.off_bias
                for c in cutlass.range_constexpr(self.num_classes):
                    bc = _load_smem_f32(bias_base + Int32(c * 4))
                    score = _fma(bc, sum_e, ex[c])
                    if score > best_val:
                        best_val = score
                        best_ex = ex[c]
                        best_idx = Int32(c)

                weight = best_ex * _rcp_fast(sum_e)
                is_skip = best_idx >= Int32(self.num_classes - 1)
                idx = best_idx
                if is_skip:
                    weight = Float32(0.0)
                    idx = Int32(0)

                routing_ptr = _bytes_of(routing)
                _store_gmem_f32(routing_ptr + Int64(m_glob) * Int64(4), weight)
                _store_gmem_i32(
                    routing_ptr + Int64(num_tokens + m_glob) * Int64(4),
                    idx,
                )

                if cutlass.const_expr(self.stage_topk):
                    staged_idx = idx
                    staged_w = weight
                    if is_skip:  # noqa: SIM102
                        if pad_expert_id >= Int32(self.num_classes - 1):
                            staged_idx = pad_expert_id
                    if cutlass.const_expr(self.has_padding):
                        pad = _load_smem_u32(sm_base + self.off_pad + (tid << Int32(2)))
                        if pad != Uint32(0):
                            staged_idx = pad_expert_id
                            staged_w = Float32(0.0)

                    idx_ptr = _bytes_of(topk_idx)
                    if cutlass.const_expr(self.idx_is_i64):
                        _store_gmem_i64(
                            idx_ptr + Int64(m_glob) * Int64(idx_stride) * Int64(8),
                            Int64(staged_idx),
                        )
                    else:
                        _store_gmem_i32(
                            idx_ptr + Int64(m_glob) * Int64(idx_stride) * Int64(4),
                            staged_idx,
                        )

                    w_ptr = _bytes_of(topk_weights)
                    if cutlass.const_expr(self.w_is_f32):
                        _store_gmem_f32(
                            w_ptr + Int64(m_glob) * Int64(w_stride) * Int64(4),
                            staged_w,
                        )
                    else:
                        _store_gmem_bf16(
                            w_ptr + Int64(m_glob) * Int64(w_stride) * Int64(2),
                            staged_w,
                        )


# ---------------------------------------------------------------------------
# TMA descriptor cache, compilation cache & Python entrypoint
# ---------------------------------------------------------------------------

_TMAP_CACHE: dict[tuple[int, int, int, int, int], torch.Tensor] = {}


def _encode_bf16_tmap(ptr: int, rows: int, box_rows: int) -> bytes:
    bf16 = cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16
    dims = [cuda.cuuint64_t(ROUTER_HIDDEN), cuda.cuuint64_t(rows)]
    strides = [cuda.cuuint64_t(ROUTER_HIDDEN * 2)]
    box = [cuda.cuuint32_t(64), cuda.cuuint32_t(box_rows)]
    elem_strides = [cuda.cuuint32_t(1), cuda.cuuint32_t(1)]
    status, tmap = cuda.cuTensorMapEncodeTiled(
        bf16,
        2,
        ptr,
        dims,
        strides,
        box,
        elem_strides,
        cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    )
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuTensorMapEncodeTiled failed: {status}")
    return bytes((ctypes.c_ubyte * 128).from_address(tmap.getPtr()))


def _get_router_tmaps(
    fc1_weight: torch.Tensor,
    fc2_weight: torch.Tensor,
    out_weight: torch.Tensor,
) -> torch.Tensor:
    key = (
        fc1_weight.data_ptr(),
        fc2_weight.data_ptr(),
        out_weight.data_ptr(),
        out_weight.shape[0],
        fc1_weight.device.index,
    )
    buf = _TMAP_CACHE.get(key)
    if buf is not None:
        return buf
    with torch.accelerator.device_index(fc1_weight.device.index):
        raw = bytearray()
        raw += _encode_bf16_tmap(fc1_weight.data_ptr(), ROUTER_HIDDEN, 128)
        raw += _encode_bf16_tmap(fc2_weight.data_ptr(), ROUTER_HIDDEN, 128)
        raw += _encode_bf16_tmap(out_weight.data_ptr(), out_weight.shape[0], 32)
    buf = torch.frombuffer(raw, dtype=torch.uint8).to(fc1_weight.device)
    _TMAP_CACHE[key] = buf
    return buf


def _fake_signature(
    idx_is_i64: bool,
    w_is_f32: bool,
    scale_is_f32: bool,
    norm_is_f32: bool,
):
    dyn = make_fake_dynamic_compact_tensor
    scale_ty = Float32 if scale_is_f32 else BFloat16
    norm_ty = Float32 if norm_is_f32 else BFloat16
    idx_ty = Int64 if idx_is_i64 else Int32
    w_ty = Float32 if w_is_f32 else BFloat16
    return (
        dyn(BFloat16, alignment=16, divisibility=ROUTER_HIDDEN),  # hidden
        dyn(BFloat16, alignment=16, divisibility=ROUTER_HIDDEN),  # states
        dyn(scale_ty, alignment=16, divisibility=ROUTER_HIDDEN),  # states_scale
        dyn(norm_ty, alignment=16, divisibility=ROUTER_HIDDEN),  # norm_w
        dyn(BFloat16, alignment=16, divisibility=ROUTER_HIDDEN),  # fc1_b
        dyn(BFloat16, alignment=16, divisibility=ROUTER_HIDDEN),  # fc2_b
        dyn(Float32, alignment=4, divisibility=1),  # biases
        dyn(Float32, alignment=4, divisibility=2),  # routing
        dyn(BFloat16, alignment=16, divisibility=ROUTER_HIDDEN),  # router_hidden
        dyn(idx_ty, alignment=4, divisibility=1),  # topk_idx
        dyn(w_ty, alignment=2, divisibility=1),  # topk_weights
        dyn(Uint8, alignment=1, divisibility=1),  # is_padding
        Int64(0),  # tmaps_ptr
        Int32(1),  # num_tokens
        Float32(1e-5),  # eps
        Int32(1),  # idx_stride
        Int32(1),  # w_stride
        Int32(1),  # pad_stride
        Int32(0),  # pad_expert_id
        make_fake_stream(),
    )


@functools.cache
def compile_router_tail(
    block_m: int,
    num_classes: int,
    use_eda: bool,
    stage_topk: bool,
    has_padding: bool,
    idx_is_i64: bool,
    w_is_f32: bool,
    scale_is_f32: bool,
    norm_is_f32: bool,
    use_pdl: bool,
    device_index: int,
):
    """Compile and cache one CuTeDSL SM100 2D-TMA mma.sync router tail."""
    kernel = ZayaRouterTailTmaMmaKernel(
        block_m=block_m,
        num_classes=num_classes,
        use_eda=use_eda,
        stage_topk=stage_topk,
        has_padding=has_padding,
        idx_is_i64=idx_is_i64,
        w_is_f32=w_is_f32,
        scale_is_f32=scale_is_f32,
        norm_is_f32=norm_is_f32,
        use_pdl=use_pdl,
    )
    args = _fake_signature(idx_is_i64, w_is_f32, scale_is_f32, norm_is_f32)
    with torch.accelerator.device_index(device_index):
        return cute.compile(kernel, *args)


@functools.cache
def _dummy_buffers(device: torch.device):
    return (
        torch.empty((1,), dtype=torch.int32, device=device),
        torch.empty((1,), dtype=torch.bfloat16, device=device),
        torch.empty((1,), dtype=torch.uint8, device=device),
    )


def supports_cutedsl_router(
    hidden: torch.Tensor,
    out_weight: torch.Tensor,
    balancing_biases: torch.Tensor,
) -> bool:
    return (
        hidden.is_cuda
        and hidden.dtype == torch.bfloat16
        and hidden.ndim == 2
        and hidden.shape[1] == ROUTER_HIDDEN
        and hidden.is_contiguous()
        and out_weight.dtype == torch.bfloat16
        and out_weight.is_contiguous()
        and out_weight.shape[1] == ROUTER_HIDDEN
        and 1 <= balancing_biases.shape[0] <= MAX_CLASSES
        and balancing_biases.dtype == torch.float32
        and balancing_biases.is_contiguous()
    )


def _select_block_m(num_tokens: int) -> int:
    if num_tokens <= 1024:
        return 8
    if num_tokens <= 2048:
        return 16
    return 32


def cutedsl_router_top1(
    hidden: torch.Tensor,
    router_states: torch.Tensor | None,
    router_states_scale: torch.Tensor | None,
    norm_weight: torch.Tensor,
    fc1_weight: torch.Tensor,
    fc1_bias: torch.Tensor,
    fc2_weight: torch.Tensor,
    fc2_bias: torch.Tensor,
    out_weight: torch.Tensor,
    balancing_biases: torch.Tensor,
    eps: float,
    staged=None,
    *,
    block_m: int | None = None,
    use_pdl: bool | None = None,
    routing: torch.Tensor | None = None,
    router_hidden: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CuTeDSL SM100 512T 2D-TMA + mma.sync fused ZAYA top-1 router tail."""
    num_tokens, size = hidden.shape
    assert size == ROUTER_HIDDEN, (
        f"Expected router_hidden_size={ROUTER_HIDDEN}, got {size}"
    )
    if routing is None:
        routing = _new_routing(hidden, 1)
    if router_hidden is None:
        router_hidden = torch.empty_like(hidden)
    if num_tokens == 0:
        return routing, router_hidden

    num_classes = balancing_biases.shape[0]
    use_eda = router_states is not None
    if block_m is None:
        block_m = _select_block_m(num_tokens)
    if use_pdl is None:
        use_pdl = _PDL

    stage_topk = staged is not None
    dummy_idx, dummy_w, dummy_pad = _dummy_buffers(hidden.device)
    if stage_topk:
        topk_idx = staged.topk_idx
        topk_weights = staged.topk_weights
        has_padding = staged.is_padding is not None
        is_padding = staged.is_padding.view(torch.uint8) if has_padding else dummy_pad
        idx_stride = int(topk_idx.stride(0))
        w_stride = int(topk_weights.stride(0))
        pad_stride = int(staged.is_padding.stride(0)) if has_padding else 1
        pad_expert_id = int(getattr(staged, "pad_expert_id", -1))
    else:
        topk_idx = dummy_idx
        topk_weights = dummy_w
        has_padding = False
        is_padding = dummy_pad
        idx_stride = 1
        w_stride = 1
        pad_stride = 1
        pad_expert_id = 0

    idx_is_i64 = topk_idx.dtype == torch.int64
    w_is_f32 = topk_weights.dtype == torch.float32
    scale_t = norm_weight if not use_eda else router_states_scale
    assert scale_t is not None
    scale_is_f32 = scale_t.dtype == torch.float32
    norm_is_f32 = norm_weight.dtype == torch.float32
    states_t = hidden if not use_eda else router_states
    assert states_t is not None

    tmaps = _get_router_tmaps(fc1_weight, fc2_weight, out_weight)
    compiled = compile_router_tail(
        block_m=block_m,
        num_classes=num_classes,
        use_eda=use_eda,
        stage_topk=stage_topk,
        has_padding=has_padding,
        idx_is_i64=idx_is_i64,
        w_is_f32=w_is_f32,
        scale_is_f32=scale_is_f32,
        norm_is_f32=norm_is_f32,
        use_pdl=bool(use_pdl),
        device_index=hidden.device.index,
    )

    def _as_1d(t: torch.Tensor, stride: int) -> torch.Tensor:
        if t.is_contiguous():
            return t.reshape(-1)
        return t.as_strided((max(t.shape[0] * max(stride, 1), 1),), (1,))

    cu_stream = cuda.CUstream(torch.cuda.current_stream(hidden.device).cuda_stream)
    compiled(
        to_cute_dynamic(hidden.reshape(-1), 16, divisibility=ROUTER_HIDDEN),
        to_cute_dynamic(states_t.reshape(-1), 16, divisibility=ROUTER_HIDDEN),
        to_cute_dynamic(scale_t.reshape(-1), 16, divisibility=ROUTER_HIDDEN),
        to_cute_dynamic(norm_weight.reshape(-1), 16, divisibility=ROUTER_HIDDEN),
        to_cute_dynamic(fc1_bias.reshape(-1), 16, divisibility=ROUTER_HIDDEN),
        to_cute_dynamic(fc2_bias.reshape(-1), 16, divisibility=ROUTER_HIDDEN),
        to_cute_dynamic(balancing_biases.reshape(-1), 4, divisibility=1),
        to_cute_dynamic(routing.T.reshape(-1), 4, divisibility=2),
        to_cute_dynamic(router_hidden.reshape(-1), 16, divisibility=ROUTER_HIDDEN),
        to_cute_dynamic(_as_1d(topk_idx, idx_stride), 4, divisibility=1),
        to_cute_dynamic(_as_1d(topk_weights, w_stride), 2, divisibility=1),
        to_cute_dynamic(_as_1d(is_padding, pad_stride), 1, divisibility=1),
        Int64(tmaps.data_ptr()),
        Int32(num_tokens),
        Float32(eps),
        Int32(idx_stride),
        Int32(w_stride),
        Int32(pad_stride),
        Int32(pad_expert_id),
        cu_stream,
    )
    return routing, router_hidden

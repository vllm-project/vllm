# Derived from FlashInfer 0.7.4
# flashinfer/gemm/kernels/dense_blockscaled_gemm_sm100.py (md5 10c379293fcb9a3dec30df8dacb2c980). Modified by NVIDIA: the epilogue applies SiTU-and-mul and MXFP8 quantization instead of the C store.
# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
# following conditions are met: 1. Redistributions of source code must retain the above copyright notice, this list
# of conditions and the following disclaimer. 2. Redistributions in binary form must reproduce the above copyright
# notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided
# with the distribution. 3. Neither the name of the copyright holder nor the names of its contributors may be used to
# endorse or promote products derived from this software without specific prior written permission.
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
# INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
# WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE
# USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""Kimi K3 shared-expert gate_up MXFP8 GEMM with a fused SiTU + MXFP8 epilogue."""
from typing import Optional, Tuple, Type, Union

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.arch import griddepcontrol_launch_dependents, griddepcontrol_wait
from cutlass.pipeline import PipelineTmaUmma, PipelineUmmaAsync

from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100 import (
    Sm100BlockScaledPersistentDenseGemmKernel,
    _l2_cache_policy,
    _per_token_fragment_plan,
)


def _ptx(code, constraints, operands, result, effects, loc=None, ip=None):
    vals = []
    kinds = [c for c in constraints.split(",") if c[:1] not in ("=", "~", "")]
    for kind, v in zip(kinds, operands):
        if hasattr(v, "toint"):
            v = v.toint(loc=loc, ip=ip)
        vals.append(v.ir_value(loc=loc, ip=ip))
    out = llvm.inline_asm(None if result is None else result.mlir_type, vals, code, constraints,
                          has_side_effects=effects, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                          loc=loc, ip=ip)
    return None if result is None else result(out)


def _tanh_ptx(x, y, p):
    """nvcc (CUDA 13) -O3 tanhf instruction sequence: input register x, output y, scratch prefix p."""
    return (
        f"abs.f32 {p}t, {x}; mul.f32 {p}m, {p}t, 0f4038AA3B; ex2.approx.ftz.f32 {p}e, {p}m; "
        f"add.f32 {p}d, {p}e, 0f3F800000; rcp.approx.ftz.f32 {p}r, {p}d; "
        f"fma.rn.f32 {p}b, {p}r, 0fC0000000, 0f3F800000; setp.ge.f32 {p}p1, {p}t, 0f41102CB4; "
        f"selp.f32 {p}b2, 0f3F800000, {p}b, {p}p1; copysign.f32 {p}big, {x}, {p}b2; mul.f32 {p}x2, {x}, {x}; "
        f"fma.rn.f32 {p}q1, {p}x2, 0f3C80F082, 0fBD563CAE; fma.rn.f32 {p}q2, {p}q1, {p}x2, 0f3E085941; "
        f"fma.rn.f32 {p}q3, {p}q2, {p}x2, 0fBEAAA9ED; fma.rn.f32 {p}q4, {p}q3, {p}x2, 0f00000000; "
        f"fma.rn.f32 {p}sm, {p}q4, {x}, {x}; setp.ge.f32 {p}p2, {p}t, 0f3F19999A; "
        f"selp.f32 {y}, {p}big, {p}sm, {p}p2; "
    )


def _tanh_regs(p):
    f = ",".join(f"{p}{n}" for n in ("t", "m", "e", "d", "r", "b", "b2", "big", "x2", "q1", "q2", "q3", "q4", "sm"))
    return f".reg .f32 {f}; .reg .pred {p}p1, {p}p2; "


def situ_ptx(beta_half_hex, inv_beta_hex, lb_hex, inv_lb_hex):
    """bf16(acc) gate/up -> bf16(SiTU) as F3 / vLLM situ_activation: ((0.5*beta) * tanh(inv_beta * g)) *
    (tanh(g * 0.5) + 1) * (linear_beta * tanh(inv_linear_beta * u)); operands $1 = g acc, $2 = u acc (FP32)."""
    return (
        "{ .reg .b16 hg, hu, ho; .reg .f32 g, u, a, ta, h, b, tb, gate, c, tc, up, o; "
        + _tanh_regs("A") + _tanh_regs("B") + _tanh_regs("C")
        + "cvt.rn.bf16.f32 hg, $1; cvt.f32.bf16 g, hg; cvt.rn.bf16.f32 hu, $2; cvt.f32.bf16 u, hu; "
        + f"mul.f32 a, {inv_beta_hex}, g; " + _tanh_ptx("a", "ta", "A")
        + f"mul.f32 h, {beta_half_hex}, ta; mul.f32 b, g, 0f3F000000; " + _tanh_ptx("b", "tb", "B")
        + "add.f32 tb, tb, 0f3F800000; mul.f32 gate, h, tb; "
        + f"mul.f32 c, {inv_lb_hex}, u; " + _tanh_ptx("c", "tc", "C")
        + f"mul.f32 up, {lb_hex}, tc; mul.f32 o, gate, up; cvt.rn.bf16.f32 ho, o; cvt.f32.bf16 $0, ho; }}"
    )


def _f32hex(v):
    import struct
    return "0f%08X" % struct.unpack("<I", struct.pack("<f", v))[0]


def situ_consts(beta, linear_beta):
    import numpy as np
    b = np.float32(beta)
    lb = np.float32(linear_beta)
    return (_f32hex(float(b * np.float32(0.5))), _f32hex(float(np.float32(1) / b)), _f32hex(float(lb)),
            _f32hex(float(np.float32(1) / lb)))


SITU_ASM = situ_ptx(*situ_consts(4.0, 25.0))


def _tanh2_ptx(X, Y, p):
    """Two lanes of the nvcc tanhf sequence; X / Y are .b64 packed pairs, FP32 arithmetic as .f32x2 (per-lane RN,
    bitwise equal to the scalar ops), MUFU / select steps per lane."""
    return (
        f"mov.b64 {{{p}x0, {p}x1}}, {X}; abs.f32 {p}t0, {p}x0; abs.f32 {p}t1, {p}x1; mov.b64 {p}T, {{{p}t0, {p}t1}}; "
        f"mul.f32x2 {p}M, {p}T, KL2E; mov.b64 {{{p}m0, {p}m1}}, {p}M; ex2.approx.ftz.f32 {p}e0, {p}m0; "
        f"ex2.approx.ftz.f32 {p}e1, {p}m1; mov.b64 {p}E, {{{p}e0, {p}e1}}; add.f32x2 {p}D, {p}E, KONE; "
        f"mov.b64 {{{p}d0, {p}d1}}, {p}D; rcp.approx.ftz.f32 {p}r0, {p}d0; rcp.approx.ftz.f32 {p}r1, {p}d1; "
        f"mov.b64 {p}R, {{{p}r0, {p}r1}}; fma.rn.f32x2 {p}B, {p}R, KM2, KONE; mov.b64 {{{p}b0, {p}b1}}, {p}B; "
        f"setp.ge.f32 {p}p0, {p}t0, 0f41102CB4; setp.ge.f32 {p}p1, {p}t1, 0f41102CB4; "
        f"selp.f32 {p}b0, 0f3F800000, {p}b0, {p}p0; selp.f32 {p}b1, 0f3F800000, {p}b1, {p}p1; "
        f"copysign.f32 {p}g0, {p}x0, {p}b0; copysign.f32 {p}g1, {p}x1, {p}b1; "
        f"mul.f32x2 {p}X2, {X}, {X}; fma.rn.f32x2 {p}Q1, {p}X2, KPA, KPB; fma.rn.f32x2 {p}Q2, {p}Q1, {p}X2, KPC; "
        f"fma.rn.f32x2 {p}Q3, {p}Q2, {p}X2, KPD; fma.rn.f32x2 {p}Q4, {p}Q3, {p}X2, KZ; "
        f"fma.rn.f32x2 {p}S, {p}Q4, {X}, {X}; mov.b64 {{{p}s0, {p}s1}}, {p}S; "
        f"setp.ge.f32 {p}q0, {p}t0, 0f3F19999A; setp.ge.f32 {p}q1, {p}t1, 0f3F19999A; "
        f"selp.f32 {p}y0, {p}g0, {p}s0, {p}q0; selp.f32 {p}y1, {p}g1, {p}s1, {p}q1; mov.b64 {Y}, {{{p}y0, {p}y1}}; "
    )


def _tanh2_regs(p):
    f = ",".join(f"{p}{n}" for n in ("x0", "x1", "t0", "t1", "m0", "m1", "e0", "e1", "d0", "d1", "r0", "r1", "b0",
                                     "b1", "g0", "g1", "s0", "s1", "y0", "y1"))
    b = ",".join(f"{p}{n}" for n in ("T", "M", "E", "D", "R", "B", "X2", "Q1", "Q2", "Q3", "Q4", "S"))
    return f".reg .f32 {f}; .reg .b64 {b}; .reg .pred {p}p0, {p}p1, {p}q0, {p}q1; "


def situ2_ptx(beta_half_hex, inv_beta_hex, lb_hex, inv_lb_hex):
    """Two activations: operands $2, $3 = gate acc (lanes 0, 1), $4, $5 = up acc; outputs $0, $1 = BF16-exact FP32."""
    consts = [("KL2E", "0f4038AA3B"), ("KONE", "0f3F800000"), ("KM2", "0fC0000000"), ("KPA", "0f3C80F082"),
              ("KPB", "0fBD563CAE"), ("KPC", "0f3E085941"), ("KPD", "0fBEAAA9ED"), ("KZ", "0f00000000"),
              ("KIB", inv_beta_hex), ("KBH", beta_half_hex), ("KHF", "0f3F000000"), ("KILB", inv_lb_hex),
              ("KLB", lb_hex)]
    code = "{ .reg .b32 hg, hu, ho, g0, g1, u0, u1, o0, o1, kc; .reg .b64 G, U, A, TA, H, BV, TB, TB1, GT, CV, TC, UP, O; "
    code += ".reg .b64 " + ", ".join(n for n, _ in consts) + "; "
    code += _tanh2_regs("A") + _tanh2_regs("B") + _tanh2_regs("C")
    for n, v in consts:
        code += f"mov.b32 kc, {v}; mov.b64 {n}, {{kc, kc}}; "
    code += ("cvt.rn.bf16x2.f32 hg, $3, $2; shl.b32 g0, hg, 16; and.b32 g1, hg, 0xFFFF0000; "
             "cvt.rn.bf16x2.f32 hu, $5, $4; shl.b32 u0, hu, 16; and.b32 u1, hu, 0xFFFF0000; "
             "mov.b64 G, {g0, g1}; mov.b64 U, {u0, u1}; mul.f32x2 A, KIB, G; ")
    code += _tanh2_ptx("A", "TA", "A")
    code += "mul.f32x2 H, KBH, TA; mul.f32x2 BV, G, KHF; "
    code += _tanh2_ptx("BV", "TB", "B")
    code += "add.f32x2 TB1, TB, KONE; mul.f32x2 GT, H, TB1; mul.f32x2 CV, KILB, U; "
    code += _tanh2_ptx("CV", "TC", "C")
    code += ("mul.f32x2 UP, KLB, TC; mul.f32x2 O, GT, UP; mov.b64 {o0, o1}, O; cvt.rn.bf16x2.f32 ho, o1, o0; "
             "shl.b32 $0, ho, 16; and.b32 $1, ho, 0xFFFF0000; }")
    return code


SITU2_ASM = situ2_ptx(*situ_consts(4.0, 25.0))
PACKED = True


@dsl_user_op
def k31_situ2(g0, g1, u0, u1, *, loc=None, ip=None):
    vals = [Float32(g0).ir_value(loc=loc, ip=ip), Float32(g1).ir_value(loc=loc, ip=ip),
            Float32(u0).ir_value(loc=loc, ip=ip), Float32(u1).ir_value(loc=loc, ip=ip)]
    ty = llvm.StructType.get_literal([Float32.mlir_type, Float32.mlir_type])
    out = llvm.inline_asm(ty, vals, SITU2_ASM, "=f,=f,f,f,f,f", has_side_effects=False, is_align_stack=False,
                          asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return (Float32(llvm.extractvalue(Float32.mlir_type, out, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(Float32.mlir_type, out, [1], loc=loc, ip=ip)))


@dsl_user_op
def k31_situ(g, u, *, loc=None, ip=None):
    return _ptx(SITU_ASM, "=f,f,f", (Float32(g), Float32(u)), Float32, False, loc, ip)


@dsl_user_op
def k31_absmax(m, x, *, loc=None, ip=None):
    return _ptx("{ .reg .f32 t; abs.f32 t, $2; max.f32 $0, $1, t; }", "=f,f,f", (Float32(m), Float32(x)), Float32,
                False, loc, ip)


@dsl_user_op
def k31_ue8m0(amax, *, loc=None, ip=None):
    code = (
        "{ .reg .pred p_zero, p_has_mant, p_exp_zero, p_tiny_sub, p_ovf; .reg .u32 bits, exp_biased, mantissa, bump, "
        "result; .reg .f32 v; "
        "mul.f32 v, $1, 0f3B124925; setp.le.f32 p_zero, v, 0f00000000; mov.b32 bits, v; shr.b32 exp_biased, bits, 23; "
        "and.b32 exp_biased, exp_biased, 255; and.b32 mantissa, bits, 0x7FFFFF; setp.ne.u32 p_has_mant, mantissa, 0; "
        "selp.u32 bump, 1, 0, p_has_mant; setp.eq.u32 p_exp_zero, exp_biased, 0; setp.le.u32 p_tiny_sub, mantissa, "
        "0x400000; and.pred p_tiny_sub, p_exp_zero, p_tiny_sub; @p_tiny_sub mov.u32 bump, 0; "
        "add.u32 result, exp_biased, bump; setp.gt.u32 p_ovf, result, 254; selp.u32 result, 254, result, p_ovf; "
        "selp.u32 $0, 0, result, p_zero; }"
    )
    return _ptx(code, "=r,f", (Float32(amax),), Uint32, False, loc, ip)


@dsl_user_op
def k31_inv_scale(e, *, loc=None, ip=None):
    code = ("{ .reg .s32 new_exp; .reg .pred p_zero; setp.eq.u32 p_zero, $1, 0; sub.s32 new_exp, 254, $1; "
            "max.s32 new_exp, new_exp, 0; shl.b32 $0, new_exp, 23; @p_zero mov.b32 $0, 0; }")
    return _ptx(code, "=f,r", (Uint32(e),), Float32, False, loc, ip)


@dsl_user_op
def k31_e4m3x4(v0, v1, v2, v3, inv, *, loc=None, ip=None):
    """Four BF16-exact FP32 values -> four E4M3 bytes (v0 lowest), as FlashInfer bfloat2_to_fp8x2_scaled."""
    code = (
        "{ .reg .f32 f0, f1, f2, f3; .reg .b16 lo, hi; "
        "mul.f32 f0, $1, $5; mul.f32 f1, $2, $5; mul.f32 f2, $3, $5; mul.f32 f3, $4, $5; "
        "min.f32 f0, f0, 0f43E00000; max.f32 f0, f0, 0fC3E00000; min.f32 f1, f1, 0f43E00000; "
        "max.f32 f1, f1, 0fC3E00000; min.f32 f2, f2, 0f43E00000; max.f32 f2, f2, 0fC3E00000; "
        "min.f32 f3, f3, 0f43E00000; max.f32 f3, f3, 0fC3E00000; "
        "cvt.rn.satfinite.e4m3x2.f32 lo, f1, f0; cvt.rn.satfinite.e4m3x2.f32 hi, f3, f2; mov.b32 $0, {lo, hi}; }"
    )
    return _ptx(code, "=r,f,f,f,f,f", (Float32(v0), Float32(v1), Float32(v2), Float32(v3), Float32(inv)), Uint32,
                False, loc, ip)


@dsl_user_op
def k31_st_v4_if(ptr, w0, w1, w2, w3, row, limit, *, loc=None, ip=None):
    code = ("{ .reg .pred p; setp.lt.s32 p, $5, $6; @p st.global.v4.b32 [$0], {$1, $2, $3, $4}; }")
    _ptx(code, "l,r,r,r,r,r,r,~{memory}", (ptr, Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3), Int32(row),
                                            Int32(limit)), None, True, loc, ip)


@dsl_user_op
def k31_st_u8_if(ptr, v, row, limit, *, loc=None, ip=None):
    code = "{ .reg .pred p; setp.lt.s32 p, $2, $3; @p st.global.u8 [$0], $1; }"
    _ptx(code, "l,r,r,r,~{memory}", (ptr, Uint32(v), Int32(row), Int32(limit)), None, True, loc, ip)


def k31_situ_q_block(rg, g_off, ru, u_off, row, col, m_rows, padded_m, q_ptr, sf_ptr, q_ld, padded_cols):
    """One 32-value MX block of one output row: rg[g_off + i] (gate acc), ru[u_off + i] (up acc), i < 32, are GEMM
    columns col + i and col + 32 + i (col % 64 == 0) -> activation columns col / 2 + i. Stores 32 E4M3 bytes
    (rows < m_rows) and one UE8M0 byte at the swizzled index (rows < padded_m)."""
    vals = []
    amax = Float32(0.0)
    if PACKED:
        for i in range(0, 32, 2):
            a0, a1 = k31_situ2(rg[g_off + i], rg[g_off + i + 1], ru[u_off + i], ru[u_off + i + 1])
            vals.append(a0)
            vals.append(a1)
            amax = k31_absmax(amax, a0)
            amax = k31_absmax(amax, a1)
    else:
        for i in range(32):
            a = k31_situ(rg[g_off + i], ru[u_off + i])
            vals.append(a)
            amax = k31_absmax(amax, a)
    e = k31_ue8m0(amax)
    inv = k31_inv_scale(e)
    words = [k31_e4m3x4(vals[4 * w], vals[4 * w + 1], vals[4 * w + 2], vals[4 * w + 3], inv) for w in range(8)]
    act_col = col // 2
    base = q_ptr + (Int64(row) * q_ld + Int64(act_col))
    k31_st_v4_if(base, words[0], words[1], words[2], words[3], row, m_rows)
    k31_st_v4_if(base + 16, words[4], words[5], words[6], words[7], row, m_rows)
    c = col // 64
    idx = (c % 4) + (c // 4) * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4 + (row // 128) * (128 * padded_cols)
    k31_st_u8_if(sf_ptr + Int64(idx), e, row, padded_m)



class K31GateUpSituKernel(Sm100BlockScaledPersistentDenseGemmKernel):
    """FlashInfer 0.7.4 MXFP8 persistent GEMM with the SiTU + MXFP8 epilogue (module docstring)."""

    def _setup_attributes(self):
        super()._setup_attributes()
        assert self.epi_tile_n == 32 or self.epi_tile_n % 64 == 0, self.epi_tile_n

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
        q_ptr: cute.Pointer,
        sf_ptr: cute.Pointer,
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

        # Compute grid size
        self.tile_sched_params, grid = self._compute_grid(
            c_tensor,
            self.cta_tile_shape_mnk,
            self.cluster_shape_mn,
            max_active_clusters,
        )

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
            self.cluster_layout_vmnk,
            self.cluster_layout_sfb_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.c_smem_layout_staged,
            self.epi_tile,
            self.tile_sched_params,
            epilogue_op,
            alpha,
            q_ptr,
            sf_ptr,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.enable_pdl,
        )
        return

    # GPU device kernel
    @cute.kernel
    def kernel(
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
        q_ptr: cute.Pointer,
        sf_ptr: cute.Pointer,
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

        if cutlass.const_expr(True):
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
                        cute.copy(
                            tiled_copy_s2t_sfa,
                            tCsSFA_compact_s2t_staged,
                            tCtSFA_compact_s2t,
                        )
                        cute.copy(
                            tiled_copy_s2t_sfb,
                            tCsSFB_compact_s2t_staged,
                            tCtSFB_compact_s2t,
                        )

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
                                tCtSFA[sf_kphase_coord].iterator,
                            )
                            tiled_mma.set(
                                tcgen05.Field.SFB,
                                tCtSFB_mma[sf_kphase_coord].iterator,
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

            # ---- SiTU(gate, up) + MXFP8 epilogue; no BF16 C store ----
            tTR_cC_k31 = tiled_copy_t2r.get_slice(epi_tidx).partition_D(
                cute.flat_divide(tCcC[((None, None), 0, 0, None, None, None)], epi_tile)
            )
            tTR_rAccU = cute.make_rmem_tensor(tTR_rAcc.shape, self.acc_dtype)
            m_rows = cute.size(mC_mnl, mode=[0])
            padded_m = (m_rows + 127) // 128 * 128
            q_ld = cute.size(mC_mnl, mode=[1]) // 2
            k31_pc = (cute.size(mC_mnl, mode=[1]) // 64 + 3) // 4 * 4

            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )

            while work_tile.is_valid_tile:
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )
                tTR_cC = tTR_cC_k31[(None, None, None, None, None, *mma_tile_coord_mnl)]
                tTR_cC = cute.group_modes(tTR_cC, 3, cute.rank(tTR_cC))

                if cutlass.const_expr(self.overlapping_accum):
                    acc_stage_index = acc_consumer_state.phase
                    reverse_subtile = (
                        cutlass.Boolean(True)
                        if acc_stage_index == 0
                        else cutlass.Boolean(False)
                    )
                else:
                    acc_stage_index = acc_consumer_state.index

                tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_stage_index)]
                acc_pipeline.consumer_wait(acc_consumer_state)
                tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
                subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])

                if cutlass.const_expr(self.epi_tile_n == 32):
                    # gate block = even subtile, up block = the next one
                    for pair_idx in cutlass.range(subtile_cnt // 2):
                        g_sub = 2 * pair_idx
                        if cutlass.const_expr(self.overlapping_accum):
                            if reverse_subtile:
                                g_sub = subtile_cnt - 2 - 2 * pair_idx
                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, g_sub + 1)], tTR_rAccU)
                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, g_sub)], tTR_rAcc)
                        cute.arch.fence_view_async_tmem_load()
                        if cutlass.const_expr(self.overlapping_accum):
                            if pair_idx == self.iter_acc_early_release_in_epilogue // 2:
                                with cute.arch.elect_one():
                                    acc_pipeline.consumer_release(acc_consumer_state)
                                acc_consumer_state.advance()
                        crd = tTR_cC[(None, None, None, g_sub)][0]
                        k31_situ_q_block(tTR_rAcc, 0, tTR_rAccU, 0, crd[0], crd[1], m_rows, padded_m, q_ptr,
                                         sf_ptr, q_ld, k31_pc)
                else:
                    # epi tile of 64 k columns: gate block in [64j, 64j + 32), up block in [64j + 32, 64j + 64)
                    for subtile_idx in cutlass.range(subtile_cnt):
                        real_subtile_idx = subtile_idx
                        if cutlass.const_expr(self.overlapping_accum):
                            if reverse_subtile:
                                real_subtile_idx = subtile_cnt - 1 - subtile_idx
                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, real_subtile_idx)], tTR_rAcc)
                        cute.arch.fence_view_async_tmem_load()
                        if cutlass.const_expr(self.overlapping_accum):
                            if subtile_idx == self.iter_acc_early_release_in_epilogue:
                                with cute.arch.elect_one():
                                    acc_pipeline.consumer_release(acc_consumer_state)
                                acc_consumer_state.advance()
                        crd = tTR_cC[(None, None, None, real_subtile_idx)][0]
                        for j in cutlass.range_constexpr(self.epi_tile_n // 64):
                            k31_situ_q_block(tTR_rAcc, 64 * j, tTR_rAcc, 64 * j + 32, crd[0], crd[1] + 64 * j,
                                             m_rows, padded_m, q_ptr, sf_ptr, q_ld, k31_pc)

                if cutlass.const_expr(not self.overlapping_accum):
                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()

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

        griddepcontrol_launch_dependents()


    @cute.jit
    def k31_wrapper(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        q_ptr: cute.Pointer,
        sf_ptr: cute.Pointer,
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
        """mA [m, k] E4M3 activations, mB [n, k] E4M3 gate/up-interleaved weight; q_ptr -> E4M3 [m, n/2],
        sf_ptr -> swizzled UE8M0 [ceil(m/128)*128 * padded(n/64)]. The C tensor exists only for the (unused) TMA
        store descriptor and the tile grid: a BF16 (m, n) view of q_ptr, never written."""
        m = cute.size(mA, mode=[0])
        k = cute.size(mA, mode=[1])
        n = cute.size(mB, mode=[0])
        a_tensor = cute.make_tensor(mA.iterator, layout=cute.make_ordered_layout((m, k, l), order=(1, 0, 2)))
        b_tensor = cute.make_tensor(mB.iterator, layout=cute.make_ordered_layout((n, k, l), order=(1, 0, 2)))
        c_tensor = cute.make_tensor(
            cute.recast_ptr(q_ptr, dtype=cutlass.BFloat16),
            layout=cute.make_ordered_layout((m, n, l), order=(1, 0, 2)),
        )
        sfa_tensor = cute.make_tensor(
            a_sf_ptr, layout=cute.make_ordered_layout((32, 4, sf_m, 4, sf_k, l), order=(2, 1, 4, 0, 3, 5))
        )
        sfb_tensor = cute.make_tensor(
            b_sf_ptr, layout=cute.make_ordered_layout((32, 4, sf_n, 4, sf_k, l), order=(2, 1, 4, 0, 3, 5))
        )
        self(a_tensor, b_tensor, sfa_tensor, sfb_tensor, c_tensor, alpha_tensor, max_active_clusters,
             current_stream, q_ptr, sf_ptr)

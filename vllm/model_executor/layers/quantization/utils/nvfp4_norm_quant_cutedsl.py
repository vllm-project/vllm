# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CuTeDSL + PDL fused Add+RMSNorm + unswizzled NVFP4 quantization for SM100+.

Targets low-latency decode batches (``M <= 512`` / ``M < 1024``) where Triton's
padded power-of-two ``K_BLOCK`` register footprint and launch latency lose to
unfused C++ ``fused_add_rms_norm`` + ``scaled_fp4_quant``.

Design (1 CTA per token, 16 elements = 1 NVFP4 scale block per thread):
- Issues non-blocking 256-bit ``weight`` prefetch (``LDG.E.256``) and loads
  ``a1_gscale`` + precomputes ``rcp_approx_ftz(a1_gscale)`` BEFORE
  ``griddepcontrol_wait()``, hiding parameter latency behind the preceding
  attention ``o_proj`` tail and the RMSNorm reduction.
- Keeps both ``h`` and ``weight`` packed as 8 ``Uint32`` BF16x2 pairs across
  ``sync_threads()`` (16 regs instead of 32 FP32 regs) for minimal register
  pressure and high SM occupancy.
- For ``K = 6144`` (GLM-5.3), launches ``384`` threads (12 warps, exact 1 block
  per thread, zero loops, zero bounds branches).
- Single block-wide FP32 sum reduction (warp reduction + 1 ``sync_threads()``).
- Stores ``residual`` (when present) and ``norm_bf16`` via 256-bit vectorized
  stores, then immediately issues ``griddepcontrol_launch_dependents()`` so the
  dependent MoE router GEMV launches its prologue while each thread finishes
  in-register NVFP4 quantization (zero cross-thread shuffles for ``amax``) and
  issues coalesced 1B ``fp4_sf`` + 8B ``fp4_out`` stores.
- Bit-exact with ``vllm::fused_add_rms_norm`` +
  ``vllm::scaled_fp4_quant(..., is_sf_swizzled_layout=False)`` using native
  SM100/SM103 PTX ``rcp.approx.ftz.f32``, ``cvt.rn.satfinite.e4m3x2.f32``,
  ``cvt.rn.f16x2.e4m3x2``, and ``cvt.rn.satfinite.e2m1x2.f32``.
"""

from __future__ import annotations

import operator
from functools import cache

import torch

from vllm.platforms import current_platform

try:
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass import BFloat16, Float32, Uint8, Uint32
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    try:
        from cutlass.memory import SmemAllocator as _SmemAllocator
    except ImportError:
        from cutlass.utils import SmemAllocator as _SmemAllocator

    from vllm.cute_utils import cvt

    HAS_CUTEDSL = True
except ImportError:  # pragma: no cover - exercised only without nvidia-cutlass-dsl
    HAS_CUTEDSL = False

# Maximum K handled by the register-resident CuTeDSL kernel (at 256 threads,
# 16384 = 1024 blocks = 4 blocks/thread = 32 Uint32 BF16x2 regs per buffer).
_MAX_CUTEDSL_K = 16384


def _select_launch_config(k: int) -> tuple[int, int, bool]:
    """Choose ``(num_threads, blocks_per_thread, exact_fit)`` for hidden dim ``k``.

    Each thread owns whole 16-element NVFP4 scale blocks so per-block ``amax``,
    E4M3FN scale conversion, and E2M1x2 packing stay 100% in registers without
    warp shuffles or shared memory.
    """
    assert k > 0 and k % 16 == 0
    num_blocks = k // 16
    if num_blocks <= 512:
        if num_blocks % 32 == 0:
            return num_blocks, 1, True
        num_threads = ((num_blocks + 31) // 32) * 32
        return num_threads, 1, False
    num_threads = 256
    blocks_per_thread = (num_blocks + num_threads - 1) // num_threads
    exact_fit = (num_blocks % num_threads) == 0
    return num_threads, blocks_per_thread, exact_fit


def is_cutedsl_norm_nvfp4_available() -> bool:
    """Return True when SM100+ CuTeDSL runtime is available on this platform."""
    return (
        HAS_CUTEDSL
        and current_platform.is_cuda()
        and current_platform.has_device_capability(100)
    )


def is_cutedsl_norm_nvfp4_supported(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    a1_gscale: torch.Tensor,
) -> bool:
    """Return True when ``(x, residual, weight, a1_gscale)`` can run on CuTeDSL."""
    if not is_cutedsl_norm_nvfp4_available():
        return False
    if (
        x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or not x.is_contiguous()
        or x.data_ptr() % 32 != 0
    ):
        return False
    k = x.shape[1]
    if k < 16 or k > _MAX_CUTEDSL_K or k % 16 != 0 or x.stride() != (k, 1):
        return False
    if (
        weight.ndim != 1
        or weight.shape[0] != k
        or weight.dtype != torch.bfloat16
        or not weight.is_cuda
        or not weight.is_contiguous()
        or weight.data_ptr() % 32 != 0
    ):
        return False
    if residual is not None and (
        residual.shape != x.shape
        or residual.dtype != torch.bfloat16
        or not residual.is_cuda
        or not residual.is_contiguous()
        or residual.stride() != (k, 1)
        or residual.data_ptr() % 32 != 0
    ):
        return False
    return (
        a1_gscale.numel() == 1
        and a1_gscale.dtype == torch.float32
        and a1_gscale.is_cuda
    )


if HAS_CUTEDSL:

    @dsl_user_op
    def _rcp_approx_ftz(a: Float32, *, loc=None, ip=None) -> Float32:
        """Fast reciprocal matching ``vllm::reciprocal_approximate_ftz``."""
        return Float32(
            llvm.inline_asm(
                T.f32(),
                [Float32(a).ir_value(loc=loc, ip=ip)],
                "rcp.approx.ftz.f32 $0, $1;",
                "=f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _cvt_f32_to_e4m3(a: Float32, *, loc=None, ip=None) -> Uint32:
        """Convert FP32 to E4M3FN byte via ``cvt.rn.satfinite.e4m3x2.f32``."""
        return Uint32(
            llvm.inline_asm(
                T.i32(),
                [Float32(a).ir_value(loc=loc, ip=ip)],
                """
                {
                    .reg .b16 fp8_pair;
                    .reg .f32 zero;
                    mov.f32 zero, 0f00000000;
                    cvt.rn.satfinite.e4m3x2.f32 fp8_pair, zero, $1;
                    cvt.u32.u16 $0, fp8_pair;
                }
                """,
                "=r,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _nvfp4_compute_output_scale_from_rcp(
        fp8_val: Uint32, rcp_global_scale: Float32, *, loc=None, ip=None
    ) -> Float32:
        """Compute ``rcp(float(sf) * rcp_global_scale)`` (0 when ``sf == 0``).

        Matches ``csrc/quantization/fp4/nvfp4_utils.cuh`` bit-for-bit while
        allowing ``rcp_global_scale = rcp.approx.ftz(global_scale)`` to be
        hoisted once per CTA before ``griddepcontrol_wait()``.
        """
        return Float32(
            llvm.inline_asm(
                T.f32(),
                [
                    Uint32(fp8_val).ir_value(loc=loc, ip=ip),
                    Float32(rcp_global_scale).ir_value(loc=loc, ip=ip),
                ],
                """
                {
                    .reg .pred p_zero;
                    .reg .b16 fp8_pair;
                    .reg .b32 h2_32;
                    .reg .b16 h_lo, h_hi;
                    .reg .f32 scale_f32, product, result;

                    cvt.u16.u32 fp8_pair, $1;
                    cvt.rn.f16x2.e4m3x2 h2_32, fp8_pair;
                    mov.b32 {h_lo, h_hi}, h2_32;
                    cvt.f32.f16 scale_f32, h_lo;

                    mul.f32 product, scale_f32, $2;
                    rcp.approx.ftz.f32 result, product;

                    setp.eq.f32 p_zero, scale_f32, 0f00000000;
                    selp.f32 $0, 0f00000000, result, p_zero;
                }
                """,
                "=f,r,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    def _make_contiguous_fake_tensor(dtype, shape, assumed_align: int):
        stride = (1,) if len(shape) == 1 else (shape[1], 1)
        return cute.runtime.make_fake_tensor(
            dtype,
            shape,
            stride,
            assumed_align=assumed_align,
        )

    class FusedAddRMSNormNVFP4Kernel:
        """CuTeDSL PDL fused Add + RMSNorm + unswizzled NVFP4 quantization."""

        def __init__(
            self,
            k: int,
            has_residual: bool,
            use_pdl: bool,
        ) -> None:
            self.k = k
            self.num_blocks = k // 16
            self.has_residual = has_residual
            self.use_pdl = use_pdl
            (
                self.num_threads,
                self.blocks_per_thread,
                self.exact_fit,
            ) = _select_launch_config(k)
            self.num_warps = self.num_threads // 32
            self.smem_bytes = (
                ((self.num_warps * 4 + 15) // 16) * 16 if self.num_warps > 1 else 0
            )

        @cute.jit
        def __call__(
            self,
            x: cute.Tensor,
            residual: cute.Tensor,
            weight: cute.Tensor,
            a1_gscale: cute.Tensor,
            norm_bf16: cute.Tensor,
            fp4_out: cute.Tensor,
            fp4_sf: cute.Tensor,
            eps: Float32,
            stream: CUstream,
        ):
            num_tokens = x.shape[0]
            self.kernel(
                x,
                residual,
                weight,
                a1_gscale,
                norm_bf16,
                fp4_out,
                fp4_sf,
                eps,
            ).launch(
                grid=(num_tokens, 1, 1),
                block=(self.num_threads, 1, 1),
                smem=self.smem_bytes,
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.jit
        def _load_add_block(
            self,
            x: cute.Tensor,
            residual: cute.Tensor,
            row,
            b,
            rX_bf16: cute.Tensor,
            rX_u32: cute.Tensor,
            rRes_bf16: cute.Tensor,
            rRes_u32: cute.Tensor,
            h_u32: cute.Tensor,
            base_u32: cutlass.Constexpr[int],
        ) -> Float32:
            cp_32B = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), Uint32, num_bits_per_copy=256
            )
            src_x = cute.local_tile(x[row, None], (16,), (b,))
            cute.copy(cp_32B, src_x, rX_bf16)
            acc = Float32(0.0)
            if cutlass.const_expr(self.has_residual):
                src_res = cute.local_tile(residual[row, None], (16,), (b,))
                cute.copy(cp_32B, src_res, rRes_bf16)
                for j in cutlass.range_constexpr(8):
                    x0, x1 = cvt.bf16x2_to_fp32x2(rX_u32[j])
                    r0, r1 = cvt.bf16x2_to_fp32x2(rRes_u32[j])
                    # Round residual sum through BF16 to match
                    # vllm::fused_add_rms_norm bit-for-bit.
                    sum_bf16 = cvt.fp32x2_to_bf16x2(x0 + r0, x1 + r1)
                    rRes_u32[j] = sum_bf16
                    h_u32[base_u32 + j] = sum_bf16
                    h0, h1 = cvt.bf16x2_to_fp32x2(sum_bf16)
                    acc = acc + h0 * h0 + h1 * h1
                cute.copy(cp_32B, rRes_bf16, src_res)
            else:
                for j in cutlass.range_constexpr(8):
                    h_pair = rX_u32[j]
                    h_u32[base_u32 + j] = h_pair
                    h0, h1 = cvt.bf16x2_to_fp32x2(h_pair)
                    acc = acc + h0 * h0 + h1 * h1
            return acc

        @cute.jit
        def _norm_store_block(
            self,
            norm_bf16: cute.Tensor,
            row,
            b,
            h_u32: cute.Tensor,
            w_u32: cute.Tensor,
            base_u32: cutlass.Constexpr[int],
            rrms: Float32,
            rNorm_bf16: cute.Tensor,
            rNorm_u32: cute.Tensor,
            rY_f32: cute.Tensor,
        ) -> Float32:
            cp_32B = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), Uint32, num_bits_per_copy=256
            )
            amax = Float32(0.0)
            for j in cutlass.range_constexpr(8):
                h0, h1 = cvt.bf16x2_to_fp32x2(h_u32[base_u32 + j])
                w0, w1 = cvt.bf16x2_to_fp32x2(w_u32[base_u32 + j])
                n0 = h0 * rrms * w0
                n1 = h1 * rrms * w1
                packed_bf16 = cvt.fp32x2_to_bf16x2(n0, n1)
                rNorm_u32[j] = packed_bf16
                # Unpack exact BF16 values stored to norm_bf16 so NVFP4 quant
                # matches unfused scaled_fp4_quant bit-for-bit.
                y0, y1 = cvt.bf16x2_to_fp32x2(packed_bf16)
                rY_f32[j * 2] = y0
                rY_f32[j * 2 + 1] = y1
                amax = cute.arch.fmax(amax, cute.math.absf(y0))
                amax = cute.arch.fmax(amax, cute.math.absf(y1))
            dst_norm = cute.local_tile(norm_bf16[row, None], (16,), (b,))
            cute.copy(cp_32B, rNorm_bf16, dst_norm)
            return amax

        @cute.jit
        def _quant_store_block(
            self,
            fp4_out: cute.Tensor,
            fp4_sf: cute.Tensor,
            row,
            b,
            amax: Float32,
            global_scale: Float32,
            rcp_gs: Float32,
            inv_six: Float32,
            rY_f32: cute.Tensor,
            rPacked_u32: cute.Tensor,
        ):
            cp_8B = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), Uint32, num_bits_per_copy=64
            )
            sf_f32 = global_scale * (amax * inv_six)
            sf_u32 = _cvt_f32_to_e4m3(sf_f32)
            fp4_sf[row, b] = Uint8(sf_u32 & Uint32(0xFF))
            out_scale = _nvfp4_compute_output_scale_from_rcp(sf_u32, rcp_gs)
            for j in cutlass.range_constexpr(16):
                rY_f32[j] = rY_f32[j] * out_scale
            rPacked_u32[0] = cvt.fp32x8_to_fp4x8(rY_f32, 0)
            rPacked_u32[1] = cvt.fp32x8_to_fp4x8(rY_f32, 8)
            dst_fp4 = cute.local_tile(fp4_out[row, None], (8,), (b,))
            cute.copy(cp_8B, rPacked_u32, cute.recast_tensor(dst_fp4, Uint32))

        @cute.kernel
        def kernel(
            self,
            x: cute.Tensor,
            residual: cute.Tensor,
            weight: cute.Tensor,
            a1_gscale: cute.Tensor,
            norm_bf16: cute.Tensor,
            fp4_out: cute.Tensor,
            fp4_sf: cute.Tensor,
            eps: Float32,
        ):
            row = cute.arch.block_idx()[0]
            tid = cute.arch.thread_idx()[0]
            warp_id = cute.arch.make_warp_uniform(tid // 32)
            lane_id = tid % 32

            cp_32B = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), Uint32, num_bits_per_copy=256
            )

            # Prefetch static layer parameters (weight + global scale) BEFORE
            # waiting on the upstream producer via PDL. For the common 1-block
            # path (K <= 8192, incl. K=6144), rW_bf16 is loaded non-blocking
            # and never touched until after sync_threads().
            if cutlass.const_expr(self.blocks_per_thread == 1):
                rW_bf16 = cute.make_rmem_tensor(16, BFloat16)
                w_u32 = cute.recast_tensor(rW_bf16, Uint32)
                if cutlass.const_expr(self.exact_fit):
                    cute.copy(cp_32B, cute.local_tile(weight, (16,), (tid,)), rW_bf16)
                else:
                    if tid < self.num_blocks:
                        cute.copy(
                            cp_32B, cute.local_tile(weight, (16,), (tid,)), rW_bf16
                        )
            else:
                w_u32 = cute.make_rmem_tensor(self.blocks_per_thread * 8, Uint32)
                rW_tmp = cute.make_rmem_tensor(16, BFloat16)
                rW_tmp_u32 = cute.recast_tensor(rW_tmp, Uint32)
                for it in cutlass.range_constexpr(self.blocks_per_thread):
                    b = tid + it * self.num_threads
                    base_u32 = it * 8
                    if cutlass.const_expr(self.exact_fit):
                        cute.copy(cp_32B, cute.local_tile(weight, (16,), (b,)), rW_tmp)
                        for j in cutlass.range_constexpr(8):
                            w_u32[base_u32 + j] = rW_tmp_u32[j]
                    else:
                        if b < self.num_blocks:
                            cute.copy(
                                cp_32B, cute.local_tile(weight, (16,), (b,)), rW_tmp
                            )
                            for j in cutlass.range_constexpr(8):
                                w_u32[base_u32 + j] = rW_tmp_u32[j]

            global_scale = Float32(a1_gscale[0])
            rcp_gs = _rcp_approx_ftz(global_scale)
            inv_six = _rcp_approx_ftz(Float32(6.0))

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            # Load x (+ optional residual), update residual in-place, and
            # accumulate per-thread sum of squares in FP32 while keeping h
            # packed as 8 Uint32 BF16x2 pairs per block across sync_threads().
            h_u32 = cute.make_rmem_tensor(self.blocks_per_thread * 8, Uint32)
            rX_bf16 = cute.make_rmem_tensor(16, BFloat16)
            rX_u32 = cute.recast_tensor(rX_bf16, Uint32)
            rRes_bf16 = cute.make_rmem_tensor(16, BFloat16)
            rRes_u32 = cute.recast_tensor(rRes_bf16, Uint32)

            local_sum_sq = Float32(0.0)
            for it in cutlass.range_constexpr(self.blocks_per_thread):
                b = tid + it * self.num_threads
                base_u32 = it * 8
                if cutlass.const_expr(self.exact_fit):
                    local_sum_sq = local_sum_sq + self._load_add_block(
                        x,
                        residual,
                        row,
                        b,
                        rX_bf16,
                        rX_u32,
                        rRes_bf16,
                        rRes_u32,
                        h_u32,
                        base_u32,
                    )
                else:
                    if b < self.num_blocks:
                        local_sum_sq = local_sum_sq + self._load_add_block(
                            x,
                            residual,
                            row,
                            b,
                            rX_bf16,
                            rX_u32,
                            rRes_bf16,
                            rRes_u32,
                            h_u32,
                            base_u32,
                        )

            # Block-wide FP32 sum reduction (single sync_threads when >1 warp).
            warp_sum = cute.arch.warp_reduction(local_sum_sq, operator.add)
            if cutlass.const_expr(self.num_warps > 1):
                smem = _SmemAllocator()
                warp_sums = smem.allocate_tensor(
                    Float32, cute.make_layout(self.num_warps), byte_alignment=16
                )
                if lane_id == 0:
                    warp_sums[warp_id] = warp_sum
                cute.arch.sync_threads()
                sum_sq = Float32(0.0)
                for w in cutlass.range_constexpr(self.num_warps):
                    sum_sq = sum_sq + warp_sums[w]
            else:
                sum_sq = warp_sum

            rrms = cute.math.rsqrt(sum_sq / Float32(self.k) + eps, fastmath=False)

            rNorm_bf16 = cute.make_rmem_tensor(16, BFloat16)
            rNorm_u32 = cute.recast_tensor(rNorm_bf16, Uint32)
            rY_f32 = cute.make_rmem_tensor(16, Float32)
            rPacked_u32 = cute.make_rmem_tensor((2,), Uint32)

            for it in cutlass.range_constexpr(self.blocks_per_thread):
                b = tid + it * self.num_threads
                base_u32 = it * 8
                amax = Float32(0.0)
                if cutlass.const_expr(self.exact_fit):
                    amax = self._norm_store_block(
                        norm_bf16,
                        row,
                        b,
                        h_u32,
                        w_u32,
                        base_u32,
                        rrms,
                        rNorm_bf16,
                        rNorm_u32,
                        rY_f32,
                    )
                else:
                    if b < self.num_blocks:
                        amax = self._norm_store_block(
                            norm_bf16,
                            row,
                            b,
                            h_u32,
                            w_u32,
                            base_u32,
                            rrms,
                            rNorm_bf16,
                            rNorm_u32,
                            rY_f32,
                        )

                # Wake the next kernel's prologue (e.g. MoE router GEMV) once
                # all norm_bf16 stores are issued; its griddepcontrol.wait
                # still orders after our final FP4/SF stores complete.
                if cutlass.const_expr(
                    self.use_pdl and it == self.blocks_per_thread - 1
                ):
                    cute.arch.griddepcontrol_launch_dependents()

                if cutlass.const_expr(self.exact_fit):
                    self._quant_store_block(
                        fp4_out,
                        fp4_sf,
                        row,
                        b,
                        amax,
                        global_scale,
                        rcp_gs,
                        inv_six,
                        rY_f32,
                        rPacked_u32,
                    )
                else:
                    if b < self.num_blocks:
                        self._quant_store_block(
                            fp4_out,
                            fp4_sf,
                            row,
                            b,
                            amax,
                            global_scale,
                            rcp_gs,
                            inv_six,
                            rY_f32,
                            rPacked_u32,
                        )

        @staticmethod
        @cache
        def compile(k: int, has_residual: bool, use_pdl: bool):
            num_tokens = cute.sym_int()
            x_fake = _make_contiguous_fake_tensor(
                BFloat16, (num_tokens, k), assumed_align=32
            )
            res_fake = _make_contiguous_fake_tensor(
                BFloat16, (num_tokens, k), assumed_align=32
            )
            w_fake = _make_contiguous_fake_tensor(BFloat16, (k,), assumed_align=32)
            gscale_fake = _make_contiguous_fake_tensor(Float32, (1,), assumed_align=4)
            norm_fake = _make_contiguous_fake_tensor(
                BFloat16, (num_tokens, k), assumed_align=32
            )
            fp4_fake = _make_contiguous_fake_tensor(
                Uint8, (num_tokens, k // 2), assumed_align=8
            )
            sf_fake = _make_contiguous_fake_tensor(
                Uint8, (num_tokens, k // 16), assumed_align=1
            )

            kernel = FusedAddRMSNormNVFP4Kernel(k, has_residual, use_pdl)
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                kernel,
                x_fake,
                res_fake,
                w_fake,
                gscale_fake,
                norm_fake,
                fp4_fake,
                sf_fake,
                Float32(0.0),
                stream,
                options="--enable-tvm-ffi",
            )


def fused_add_rms_norm_nvfp4_quant_cutedsl(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
    a1_gscale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Run CuTeDSL + PDL fused Add + RMSNorm + unswizzled NVFP4 quantization.

    Updates ``residual`` in-place when provided. Returns
    ``(norm_bf16, residual, fp4_packed, fp4_sf)`` where ``fp4_packed`` is
    ``uint8 (M, K // 2)`` and ``fp4_sf`` is ``float8_e4m3fn (M, K // 16)``.
    """
    if not HAS_CUTEDSL:
        raise RuntimeError(
            "nvidia-cutlass-dsl is required for fused_add_rms_norm_nvfp4_quant_cutedsl"
        )
    assert is_cutedsl_norm_nvfp4_supported(x, residual, weight, a1_gscale), (
        f"Unsupported inputs for CuTeDSL fused norm+NVFP4 quant: "
        f"x.shape={tuple(x.shape)}, x.dtype={x.dtype}, "
        f"weight.dtype={weight.dtype}, has_residual={residual is not None}"
    )
    m, k = x.shape
    norm_bf16 = torch.empty((m, k), dtype=x.dtype, device=x.device)
    fp4_out = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
    fp4_sf = torch.empty((m, k // 16), dtype=torch.uint8, device=x.device)
    if m == 0:
        return norm_bf16, residual, fp4_out, fp4_sf.view(torch.float8_e4m3fn)

    has_residual = residual is not None
    res_tensor = residual if has_residual else x
    use_pdl = current_platform.is_arch_support_pdl()
    compiled = FusedAddRMSNormNVFP4Kernel.compile(k, has_residual, use_pdl)
    compiled(
        x,
        res_tensor,
        weight,
        a1_gscale.view(1),
        norm_bf16,
        fp4_out,
        fp4_sf,
        float(eps),
    )
    return norm_bf16, residual, fp4_out, fp4_sf.view(torch.float8_e4m3fn)

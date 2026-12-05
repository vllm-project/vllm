# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused dual-output Add+RMSNorm + NVFP4 quantization kernel for SM100/SM103.

Produces ``(norm_bf16, residual, fp4_packed, fp4_sf)`` in a single kernel launch:
  - ``norm_bf16 [M, K]`` (BF16): consumed by MoE router + overlapped shared experts
  - ``residual  [M, K]`` (BF16): updated in-place matching ``vllm::fused_add_rms_norm``
  - ``fp4_packed [M, K // 2]`` (uint8): packed E2M1x2 (low nibble = even)
  - ``fp4_sf [M, K // 16]`` (uint8): row-major E4M3FN block scales
    (``is_sf_swizzled_layout=False``), directly consumable by
    ``FlashInferNVLinkOneSidedPrepareAndFinalize`` and ``NaiveDPEP`` dispatch.

Eliminates all 75 MoE ``cvt_fp16_to_fp4_sf_major`` launches and BF16 re-reads
on GLM-5.3 decode and prefill.
"""

from __future__ import annotations

import torch

import vllm.envs as envs
from vllm.model_executor.layers.quantization.utils.nvfp4_norm_quant_cutedsl import (
    fused_add_rms_norm_nvfp4_quant_cutedsl,
    is_cutedsl_norm_nvfp4_supported,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

# Prefill threshold where the Triton kernel beats unfused C++ (1.27x at M=8192).
# Below this threshold, dispatch to the low-latency CuTeDSL + PDL kernel when
# available on SM100+.
_FUSED_NORM_NVFP4_TRITON_MIN_TOKENS = 1024


@triton.jit
def _fused_add_rms_norm_nvfp4_quant_kernel(
    x_ptr,
    residual_ptr,
    weight_ptr,
    a1_gscale_ptr,
    norm_bf16_ptr,
    fp4_out_ptr,
    fp4_sf_ptr,
    x_stride_m,
    res_stride_m,
    norm_stride_m,
    fp4_stride_m,
    sf_stride_m,
    eps,
    K: tl.constexpr,
    K_BLOCK: tl.constexpr,
    NUM_SF: tl.constexpr,
    NUM_SF_BLOCK: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, K_BLOCK)
    col_mask = cols < K

    x = tl.load(x_ptr + row * x_stride_m + cols, mask=col_mask, other=0.0).to(
        tl.float32
    )
    if HAS_RESIDUAL:
        res = tl.load(
            residual_ptr + row * res_stride_m + cols, mask=col_mask, other=0.0
        ).to(tl.float32)
        h_cast = (x + res).to(residual_ptr.dtype.element_ty)
        tl.store(residual_ptr + row * res_stride_m + cols, h_cast, mask=col_mask)
        h = h_cast.to(tl.float32)
    else:
        h = x

    w = tl.load(weight_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(h * h, axis=0) / K
    rrms = tl.rsqrt(mean_sq + eps)
    norm_bf16 = (h * rrms * w).to(norm_bf16_ptr.dtype.element_ty)
    tl.store(norm_bf16_ptr + row * norm_stride_m + cols, norm_bf16, mask=col_mask)

    # Round through BF16 to match unfused RMSNorm -> scaled_fp4_quant bit-for-bit.
    y = tl.reshape(norm_bf16.to(tl.float32), (NUM_SF_BLOCK, 16))
    amax = tl.max(tl.abs(y), axis=1)
    global_scale = tl.load(a1_gscale_ptr).to(tl.float32)

    # NVFP4 per-16-element E4M3FN block scale: sf = e4m3(global_scale * amax / 6.0)
    sf_f32 = global_scale * (amax * (1.0 / 6.0))
    sf_fp8 = tl.minimum(sf_f32, 448.0).to(tl.float8e4nv)
    sf_u8 = sf_fp8.to(tl.uint8, bitcast=True)
    sf_offs = tl.arange(0, NUM_SF_BLOCK)
    tl.store(
        fp4_sf_ptr + row * sf_stride_m + sf_offs,
        sf_u8,
        mask=sf_offs < NUM_SF,
    )

    sf_deq = sf_fp8.to(tl.float32)
    out_scale = tl.where(sf_deq != 0.0, global_scale / sf_deq, 0.0)
    q_scaled = y * out_scale[:, None]

    # Pack 2 E2M1 nibbles per byte (low nibble = even, high nibble = odd) using
    # SM100/SM103 hardware cvt.rn.satfinite.e2m1x2.f32 (exact match to CUDA kernel).
    qp = tl.reshape(q_scaled, (K_BLOCK // 2, 2))
    sel = tl.arange(0, 2)[None, :]
    even = tl.sum(tl.where(sel == 0, qp, 0.0), axis=1)
    odd = tl.sum(tl.where(sel == 1, qp, 0.0), axis=1)
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 t; .reg .b32 w;"
        " cvt.rn.satfinite.e2m1x2.f32 t, $2, $1;"
        " mov.b32 w, {t, t, t, t}; and.b32 $0, w, 255; }",
        "=r,f,f",
        [even, odd],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)
    byte_offs = tl.arange(0, K_BLOCK // 2)
    tl.store(
        fp4_out_ptr + row * fp4_stride_m + byte_offs,
        packed,
        mask=byte_offs < (K // 2),
    )


def should_use_fused_norm_nvfp4(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    a1_gscale: torch.Tensor,
) -> bool:
    """Return True when fused Add+RMSNorm+NVFP4 beats the unfused C++ path.

    - ``M >= 1024`` (prefill): uses the Triton fused kernel.
    - ``M < 1024`` (decode / mid-batch): uses the CuTeDSL + PDL fused kernel
      when ``VLLM_FUSED_NORM_NVFP4_CUTEDSL=1`` and inputs satisfy its SM100+
      alignment/dtype constraints.
    """
    if x.shape[0] >= _FUSED_NORM_NVFP4_TRITON_MIN_TOKENS:
        return True
    return envs.VLLM_FUSED_NORM_NVFP4_CUTEDSL and is_cutedsl_norm_nvfp4_supported(
        x, residual, weight, a1_gscale
    )


def fused_add_rms_norm_nvfp4_quant_triton(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
    a1_gscale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Triton implementation of fused Add+RMSNorm + unswizzled NVFP4 quant."""
    assert x.ndim == 2 and x.is_contiguous()
    m, k = x.shape
    assert k % 16 == 0, f"K={k} must be divisible by 16 for NVFP4 quantization"
    assert a1_gscale.numel() == 1 and a1_gscale.dtype == torch.float32

    norm_bf16 = torch.empty_like(x)
    fp4_out = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
    fp4_sf = torch.empty((m, k // 16), dtype=torch.uint8, device=x.device)
    if m == 0:
        return norm_bf16, residual, fp4_out, fp4_sf.view(torch.float8_e4m3fn)

    k_block = 1 << (k - 1).bit_length()
    num_sf = k // 16
    num_sf_block = k_block // 16
    has_residual = residual is not None
    res_tensor = residual if has_residual else x
    assert res_tensor.is_contiguous()

    use_pdl = current_platform.is_arch_support_pdl()
    _fused_add_rms_norm_nvfp4_quant_kernel[(m,)](
        x,
        res_tensor,
        weight,
        a1_gscale,
        norm_bf16,
        fp4_out,
        fp4_sf,
        x.stride(0),
        res_tensor.stride(0),
        norm_bf16.stride(0),
        fp4_out.stride(0),
        fp4_sf.stride(0),
        eps,
        K=k,
        K_BLOCK=k_block,
        NUM_SF=num_sf,
        NUM_SF_BLOCK=num_sf_block,
        HAS_RESIDUAL=has_residual,
        USE_PDL=use_pdl,
        launch_pdl=use_pdl,
        num_warps=8,
    )
    return norm_bf16, residual, fp4_out, fp4_sf.view(torch.float8_e4m3fn)


def fused_add_rms_norm_nvfp4_quant(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
    a1_gscale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Fused (optional residual add) + RMSNorm + unswizzled NVFP4 quantization.

    Updates ``residual`` in-place when provided. Returns
    ``(norm_bf16, residual, fp4_packed, fp4_sf)`` where ``fp4_packed`` has shape
    ``(M, K // 2)`` (uint8) and ``fp4_sf`` has shape ``(M, K // 16)``
    (``torch.float8_e4m3fn``, row-major scales matching
    ``scaled_fp4_quant(..., is_sf_swizzled_layout=False)``).

    Dispatches to the SM100+ CuTeDSL + PDL kernel for all ``M`` when enabled
    and supported (beating both unfused C++ and Triton across decode and
    prefill), falling back to Triton when CuTeDSL is disabled or unsupported.
    """
    if envs.VLLM_FUSED_NORM_NVFP4_CUTEDSL and is_cutedsl_norm_nvfp4_supported(
        x, residual, weight, a1_gscale
    ):
        return fused_add_rms_norm_nvfp4_quant_cutedsl(
            x, residual, weight, eps, a1_gscale
        )
    return fused_add_rms_norm_nvfp4_quant_triton(x, residual, weight, eps, a1_gscale)

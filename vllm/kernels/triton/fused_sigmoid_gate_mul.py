# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused sigmoid-gate-multiply Triton kernel: `out = x * sigmoid(gate)`."""

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


@triton.jit
def _fused_sigmoid_gate_mul_kernel(
    x_ptr,
    gate_ptr,
    out_ptr,
    scale_ptr,
    hidden,
    x_stride_t,
    gate_stride_t,
    out_stride_t,
    scale_stride,
    BLOCK: tl.constexpr,
    QUANT_FP8: tl.constexpr,
    QUANT_BLOCK_FP8: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < hidden

    x = tl.load(x_ptr + row * x_stride_t + offs, mask=mask, other=0.0)
    g = tl.load(gate_ptr + row * gate_stride_t + offs, mask=mask, other=0.0)
    out = x.to(tl.float32) * tl.sigmoid(g.to(tl.float32))
    if QUANT_FP8 or QUANT_BLOCK_FP8:
        # Quantize the rounded product, as in the unfused chain.
        out = out.to(x_ptr.dtype.element_ty).to(tl.float32)
        if QUANT_BLOCK_FP8:
            out = out.reshape(BLOCK // 128, 128)
            scale = tl.math.div_rn(tl.maximum(tl.max(tl.abs(out), 1), 1e-10), 448.0)
            groups = tl.program_id(1) * (BLOCK // 128) + tl.arange(0, BLOCK // 128)
            tl.store(
                scale_ptr + groups * scale_stride + row,
                scale,
                mask=groups * 128 < hidden,
            )
            out = (out * tl.math.div_rn(1.0, scale[:, None])).reshape(BLOCK)
        else:
            scale = tl.load(scale_ptr)
            out = out * tl.math.div_rn(1.0, scale)
        out = tl.clamp(out, -448.0, 448.0)
    tl.store(
        out_ptr + row * out_stride_t + offs,
        out.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def fused_sigmoid_gate_mul(
    x: torch.Tensor, gate: torch.Tensor, scale: torch.Tensor | None = None
) -> torch.Tensor:
    """Compute `x * sigmoid(gate)` in a single Triton kernel.

    Falls back to the eager `x * torch.sigmoid(gate)` sequence unless both
    inputs are same-shape, same-dtype, contiguous 2D CUDA tensors.

    Args:
        x: (num_tokens, hidden) tensor, e.g. attention output.
        gate: (num_tokens, hidden) pre-sigmoid gate.
        scale: optional static per-tensor FP8 scale. When given, the result is
            quantized to float8_e4m3fn; ineligible inputs take the eager
            sequence followed by scaled_fp8_quant.

    Returns:
        A fresh (num_tokens, hidden) tensor with x's dtype (or FP8) and device.

    """
    if (
        x.ndim != 2
        or x.shape != gate.shape
        or x.dtype != gate.dtype
        or not x.is_contiguous()
        or not gate.is_contiguous()
        or not x.is_cuda
        # The FP8 output is hardcoded to e4m3fn; ROCm GEMMs take fnuz.
        or (scale is not None and not current_platform.is_cuda())
    ):
        out = x * torch.sigmoid(gate)
        if scale is None:
            return out
        # Strided gate view (num_heads == 1 per TP rank): quantize the eager
        # result, matching the unfused chain.
        from vllm import _custom_ops as ops

        return ops.scaled_fp8_quant(out, scale, group_shape=(-1, -1))[0]

    num_tokens, hidden = x.shape
    out = torch.empty_like(x, dtype=x.dtype if scale is None else torch.float8_e4m3fn)
    if num_tokens == 0 or hidden == 0:
        return out

    if hidden <= 1024:
        block = triton.next_power_of_2(hidden)
        num_warps = 4
    elif hidden <= 4096:
        block = 1024
        num_warps = 4
    else:
        block = 2048
        num_warps = 8

    grid = (num_tokens, triton.cdiv(hidden, block))
    _fused_sigmoid_gate_mul_kernel[grid](
        x,
        gate,
        out,
        scale if scale is not None else x,
        hidden,
        x.stride(0),
        gate.stride(0),
        out.stride(0),
        0,
        BLOCK=block,
        QUANT_FP8=scale is not None,
        num_warps=num_warps,
    )
    return out


def fused_sigmoid_gate_mul_fp8_block(
    x: torch.Tensor, gate: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse the gate with FP8 group-128 quantization and column-major scales."""
    assert x.ndim == 2 and x.shape[-1] % 128 == 0
    if (
        not current_platform.is_cuda()
        or not x.is_cuda
        or x.shape != gate.shape
        or x.dtype != gate.dtype
        or not x.is_contiguous()
        or not gate.is_contiguous()
    ):
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            per_token_group_quant_fp8,
        )

        return per_token_group_quant_fp8(
            fused_sigmoid_gate_mul(x, gate),
            128,
            column_major_scales=True,
            use_ue8m0=False,
        )

    num_tokens, hidden = x.shape
    out = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty(
        (hidden // 128, num_tokens), dtype=torch.float32, device=x.device
    ).t()
    if num_tokens and hidden:
        block = 128 if num_tokens < 32 else 1024
        _fused_sigmoid_gate_mul_kernel[(num_tokens, triton.cdiv(hidden, block))](
            x,
            gate,
            out,
            scales,
            hidden,
            x.stride(0),
            gate.stride(0),
            out.stride(0),
            scales.stride(1),
            BLOCK=block,
            QUANT_FP8=False,
            QUANT_BLOCK_FP8=True,
            num_warps=4,
        )
    return out, scales

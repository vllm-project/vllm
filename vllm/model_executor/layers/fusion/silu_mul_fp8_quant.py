# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused SiLU-and-mul + dynamic per-token FP8 quantization in Triton."""

import torch

from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
    kFp8DynamicTokenSym,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_FP8_MIN, _FP8_MAX = get_fp8_min_max()
# Match vLLM's dynamic per-token FP8 minimum scale floor (1 / (fp8_max * 512))
# from csrc/quantization/utils.cuh and quantization/online/fp8.py.
_MIN_SCALING_FACTOR = 1.0 / (_FP8_MAX * 512.0)
_SINGLE_PASS_ALWAYS_MAX_D = 4096
_SINGLE_PASS_DECODE_MAX_D = 16384
_SINGLE_PASS_DECODE_MAX_M = 512


@triton.jit
def _silu_and_mul_fp8_token_quant_single_pass_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    stride_x_row,
    stride_out_row,
    d,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    MIN_SCALE: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_x_ptr = x_ptr + row * stride_x_row
    row_out_ptr = out_ptr + row * stride_out_row

    cols0 = tl.arange(0, B0)
    mask0 = cols0 < d
    gate0 = tl.load(row_x_ptr + cols0, mask=mask0, other=0.0).to(tl.float32)
    up0 = tl.load(row_x_ptr + d + cols0, mask=mask0, other=0.0).to(tl.float32)
    act0 = (gate0 * tl.sigmoid(gate0)) * up0
    amax = tl.max(tl.where(mask0, tl.abs(act0), 0.0), axis=0)

    if B1 > 0:
        cols1 = B0 + tl.arange(0, B1)
        mask1 = cols1 < d
        gate1 = tl.load(row_x_ptr + cols1, mask=mask1, other=0.0).to(tl.float32)
        up1 = tl.load(row_x_ptr + d + cols1, mask=mask1, other=0.0).to(tl.float32)
        act1 = (gate1 * tl.sigmoid(gate1)) * up1
        amax = tl.maximum(amax, tl.max(tl.where(mask1, tl.abs(act1), 0.0), axis=0))

    scale = tl.maximum(amax / FP8_MAX, MIN_SCALE)
    inv_scale = 1.0 / scale
    tl.store(scale_ptr + row, scale)

    q0 = tl.maximum(tl.minimum(act0 * inv_scale, FP8_MAX), FP8_MIN)
    tl.store(row_out_ptr + cols0, q0.to(out_ptr.dtype.element_ty), mask=mask0)
    if B1 > 0:
        q1 = tl.maximum(tl.minimum(act1 * inv_scale, FP8_MAX), FP8_MIN)
        tl.store(row_out_ptr + cols1, q1.to(out_ptr.dtype.element_ty), mask=mask1)


@triton.jit
def _silu_and_mul_fp8_token_quant_tiled_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    stride_x_row,
    stride_out_row,
    d,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    MIN_SCALE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_x_ptr = x_ptr + row * stride_x_row
    row_out_ptr = out_ptr + row * stride_out_row

    # Pass 1: find per-row amax across tiles of BLOCK_D
    amax = 0.0
    for col_start in range(0, d, BLOCK_D):
        cols = col_start + tl.arange(0, BLOCK_D)
        mask = cols < d
        gate = tl.load(row_x_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(row_x_ptr + d + cols, mask=mask, other=0.0).to(tl.float32)
        act = (gate * tl.sigmoid(gate)) * up
        tile_max = tl.max(tl.where(mask, tl.abs(act), 0.0), axis=0)
        amax = tl.maximum(amax, tile_max)

    scale = tl.maximum(amax / FP8_MAX, MIN_SCALE)
    inv_scale = 1.0 / scale
    tl.store(scale_ptr + row, scale)

    # Pass 2: quantize and store
    for col_start in range(0, d, BLOCK_D):
        cols = col_start + tl.arange(0, BLOCK_D)
        mask = cols < d
        gate = tl.load(row_x_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(row_x_ptr + d + cols, mask=mask, other=0.0).to(tl.float32)
        act = (gate * tl.sigmoid(gate)) * up
        quantized = tl.maximum(tl.minimum(act * inv_scale, FP8_MAX), FP8_MIN)
        tl.store(row_out_ptr + cols, quantized.to(out_ptr.dtype.element_ty), mask=mask)


def _silu_and_mul_fp8_dynamic_token_quant_fake(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    d = x.shape[-1] // 2
    out_shape = x.shape[:-1] + (d,)
    num_tokens = x.numel() // x.shape[-1] if x.shape[-1] != 0 else 0
    out = torch.empty(out_shape, dtype=current_platform.fp8_dtype(), device=x.device)
    scales = torch.empty((num_tokens, 1), dtype=torch.float32, device=x.device)
    return out, scales


def _silu_and_mul_fp8_dynamic_token_quant_impl(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert x.ndim in (2, 3), f"Input must be 2D or 3D, got {x.shape}"
    assert x.shape[-1] % 2 == 0, f"Last dim must be even, got {x.shape[-1]}"
    d = x.shape[-1] // 2
    out_shape = x.shape[:-1] + (d,)
    x_2d = x.reshape(-1, x.shape[-1])
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    num_tokens = x_2d.shape[0]

    out_2d = torch.empty(
        (num_tokens, d), dtype=current_platform.fp8_dtype(), device=x.device
    )
    scales = torch.empty((num_tokens, 1), dtype=torch.float32, device=x.device)

    if num_tokens != 0 and d != 0:
        grid = (num_tokens,)
        use_single_pass = d <= _SINGLE_PASS_ALWAYS_MAX_D or (
            d <= _SINGLE_PASS_DECODE_MAX_D and num_tokens <= _SINGLE_PASS_DECODE_MAX_M
        )
        if use_single_pass:
            if d <= 128:
                b0, b1 = 128, 0
            else:
                b0 = 1 << (d.bit_length() - 1)
                rem = d - b0
                b1 = max(triton.next_power_of_2(rem), 16) if rem > 0 else 0
            total_lanes = b0 + b1
            if total_lanes <= 1024:
                num_warps = 4
            elif total_lanes > 8192 and current_platform.is_cuda():
                num_warps = 16
            else:
                num_warps = 8
            _silu_and_mul_fp8_token_quant_single_pass_kernel[grid](
                x_2d,
                out_2d,
                scales,
                x_2d.stride(0),
                out_2d.stride(0),
                d,
                FP8_MIN=_FP8_MIN,
                FP8_MAX=_FP8_MAX,
                MIN_SCALE=_MIN_SCALING_FACTOR,
                B0=b0,
                B1=b1,
                num_warps=num_warps,
            )
        else:
            _silu_and_mul_fp8_token_quant_tiled_kernel[grid](
                x_2d,
                out_2d,
                scales,
                x_2d.stride(0),
                out_2d.stride(0),
                d,
                FP8_MIN=_FP8_MIN,
                FP8_MAX=_FP8_MAX,
                MIN_SCALE=_MIN_SCALING_FACTOR,
                BLOCK_D=2048,
                num_warps=8,
            )

    return out_2d.view(out_shape), scales


# Keep M-dependent launch geometry outside Dynamo so piecewise/dynamic-M graphs
# capture cleanly without shape guards or graph breaks.
direct_register_custom_op(
    op_name="silu_and_mul_fp8_dynamic_token_quant",
    op_func=_silu_and_mul_fp8_dynamic_token_quant_impl,
    fake_impl=_silu_and_mul_fp8_dynamic_token_quant_fake,
)


def silu_and_mul_fp8_dynamic_token_quant(
    x: torch.Tensor, linear: LinearBase
) -> QuantizedActivation:
    """SiluAndMul followed by dynamic per-token symmetric FP8 quantization."""
    out, scales = torch.ops.vllm.silu_and_mul_fp8_dynamic_token_quant(x)
    return QuantizedActivation(
        data=out,
        scale=scales,
        orig_dtype=x.dtype,
        orig_shape=out.shape,
        quant_key=kFp8DynamicTokenSym,
    )

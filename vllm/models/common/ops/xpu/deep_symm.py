# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch
import torch.nn.functional as F

from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group
from vllm.model_executor.layers.linear import LinearBase

from .collective_gemm import linear_bias, resolve_quant_kernel, row_parallel_bias

# Matches deep_symm.async_tp._MIN_M_FOR_ASYNC_TP.
MIN_TOKENS_PER_RANK = 128
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def is_quant_supported(linear: LinearBase) -> tuple[bool, str]:
    from vllm.model_executor.kernels.linear.fp8.xpu import (
        XPUFp8BlockLinearKernel,
        XPUW8A8Fp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp4.xpu import XPUMxFp4LinearKernel
    from vllm.model_executor.kernels.linear.mxfp8.xpu import XPUMxFp8LinearKernel

    kernel = resolve_quant_kernel(linear)
    if isinstance(
        kernel,
        (XPUMxFp8LinearKernel, XPUMxFp4LinearKernel, XPUW8A8Fp8LinearKernel),
    ):
        return True, ""
    if isinstance(kernel, XPUFp8BlockLinearKernel):
        if not kernel.apply_input_quant:
            return False, "weight-only block FP8 is not supported by DeepSymm async_tp"
        weight = getattr(linear, "weight", None)
        if weight is not None and weight.shape[0] % 128 != 0:
            return False, "ragged-N block FP8 is not supported by DeepSymm async_tp"
        return True, ""
    return False, f"unsupported quant kernel {type(kernel).__name__}"


def _dequantize_blockwise(
    activation_q: torch.Tensor, activation_scale: torch.Tensor, block_size: int
) -> torch.Tensor:
    width = activation_q.shape[-1]
    blocked = activation_q.to(torch.float32).unflatten(
        -1, (width // block_size, block_size)
    )
    if activation_scale.dtype in (torch.uint8, torch.float8_e8m0fnu):
        descale = torch.exp2(
            activation_scale.view(torch.uint8).to(torch.float32) - 127.0
        )
    else:
        descale = activation_scale.to(torch.float32)
    return (blocked * descale.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)


def _dequantize_e2m1(
    activation_q: torch.Tensor, activation_scale: torch.Tensor
) -> torch.Tensor:
    packed = activation_q.view(torch.uint8)
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=packed.device)
    lut = torch.cat([lut, -lut])
    lo = lut[(packed & 0xF).long()]
    hi = lut[(packed >> 4).long()]
    values = torch.stack([lo, hi], dim=-1).flatten(-2)
    blocked = values.unflatten(-1, (activation_scale.shape[-1], 32))
    descale = torch.exp2(activation_scale.view(torch.uint8).to(torch.float32) - 127.0)
    return (blocked * descale.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)


def prepare_scaled_inputs(
    linear: LinearBase, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Any, Any, str]:
    """Return `(a_q, b_q, a_scale, b_scale, recipe_a, recipe_b, kind)`."""
    from deep_symm import async_tp

    from vllm.model_executor.kernels.linear.fp8.block_base import FP8BlockParams
    from vllm.model_executor.kernels.linear.fp8.xpu import (
        XPUFp8BlockLinearKernel,
        XPUW8A8Fp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp4.xpu import XPUMxFp4LinearKernel
    from vllm.model_executor.kernels.linear.mxfp8.xpu import XPUMxFp8LinearKernel

    kernel = resolve_quant_kernel(linear)
    x_2d = x.view(-1, x.shape[-1])

    if isinstance(kernel, XPUMxFp8LinearKernel):
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            xpu_mxfp8_quantize,
        )

        a_q, a_scale = xpu_mxfp8_quantize(x_2d)
        if a_scale.dtype == torch.uint8:
            a_scale = a_scale.view(torch.float8_e8m0fnu)
        b_q = linear.weight.t()
        b_scale = linear.weight_scale.contiguous()
        if b_scale.dtype == torch.uint8:
            b_scale = b_scale.view(torch.float8_e8m0fnu)
        return (
            a_q,
            b_q,
            a_scale,
            b_scale,
            async_tp.ScalingType.BlockWise1x32,
            async_tp.ScalingType.BlockWise1x32,
            "mxfp8",
        )

    if isinstance(kernel, XPUMxFp4LinearKernel):
        from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
            xpu_mxfp4_quantize,
        )

        a_q, a_scale = xpu_mxfp4_quantize(x_2d)
        if a_scale.dtype == torch.uint8:
            a_scale = a_scale.view(torch.float8_e8m0fnu)
        b_q = linear.weight
        b_scale = linear.weight_scale.t().contiguous()
        if b_scale.dtype == torch.uint8:
            b_scale = b_scale.view(torch.float8_e8m0fnu)
        return (
            a_q,
            b_q,
            a_scale,
            b_scale,
            async_tp.ScalingType.BlockWise1x32,
            async_tp.ScalingType.BlockWise1x32,
            "mxfp4",
        )

    if isinstance(kernel, XPUFp8BlockLinearKernel) and kernel.apply_input_quant:
        params = FP8BlockParams.from_layer(linear)
        a_q, a_scale = kernel.quant_fp8(
            x_2d,
            params.input_scale,
            params.input_scale_ub,
            use_triton=kernel.use_triton,
        )
        if a_scale.dtype == torch.uint8:
            a_scale = a_scale.view(torch.float8_e8m0fnu)
        b_q = params.weight.t()
        b_scale = params.block_scale.t()
        if b_scale.dtype == torch.uint8:
            b_scale = b_scale.view(torch.float8_e8m0fnu)
        # XPU scaled_mm_v2 requires matching block scale dtypes. Widen
        # E8M0 rather than rounding dynamic FP32 scales to powers of two.
        if a_scale.dtype != b_scale.dtype:
            a_scale = a_scale.float()
            b_scale = b_scale.float()
        return (
            a_q,
            b_q,
            a_scale,
            b_scale,
            async_tp.ScalingType.BlockWise1x128,
            async_tp.ScalingType.BlockWise128x128,
            "block_fp8",
        )

    if isinstance(kernel, XPUW8A8Fp8LinearKernel):
        static_scale = getattr(linear, "input_scale", None)
        upper_bound = getattr(linear, "input_scale_upper_bound", None)
        a_q, a_scale = kernel.quant_fp8(x_2d, static_scale, upper_bound)
        b_scale = linear.weight_scale
        recipe_a = (
            async_tp.ScalingType.TensorWise
            if a_scale.numel() == 1
            else async_tp.ScalingType.RowWise
        )
        recipe_b = (
            async_tp.ScalingType.TensorWise
            if b_scale.numel() == 1
            else async_tp.ScalingType.RowWise
        )
        return (
            a_q,
            linear.weight,
            a_scale,
            b_scale,
            recipe_a,
            recipe_b,
            "fp8",
        )

    raise TypeError(f"Unsupported DeepSymm quant kernel: {type(kernel).__name__}")


def bf16_all_gather_gemm(
    linear: LinearBase,
    x: torch.Tensor,
    num_tokens: int,
    *,
    return_A: bool,
    out_dtype: torch.dtype | None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    from deep_symm import async_tp

    kwargs: dict[str, Any] = {"return_A": return_A}
    if out_dtype is not None:
        kwargs["out_dtype"] = out_dtype
    result = async_tp.fused_all_gather_matmul(
        x.contiguous(),
        linear.weight.t(),
        gather_dim=0,
        group_name=get_tp_group().device_group.group_name,
        **kwargs,
    )
    bias = linear_bias(linear)
    if return_A:
        gathered_a, out = result
        gathered_a = gathered_a[:num_tokens]
        out = out[:num_tokens]
        if bias is not None:
            out = out + bias
        return gathered_a, out
    out = result[:num_tokens]
    return out + bias if bias is not None else out


def quant_all_gather_gemm(
    linear: LinearBase,
    x: torch.Tensor,
    num_tokens: int,
    *,
    return_A: bool,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    from deep_symm import async_tp

    a_q, b_q, a_scale, b_scale, recipe_a, recipe_b, kind = prepare_scaled_inputs(
        linear, x
    )
    result = async_tp.fused_all_gather_scaled_matmul_v2(
        a_q,
        b_q,
        a_scale,
        b_scale,
        recipe_a,
        recipe_b,
        gather_dim=0,
        group_name=get_tp_group().device_group.group_name,
        bias=linear_bias(linear),
        result_scale=None,
        out_dtype=torch.bfloat16,
        use_fast_accum=False,
        return_A=return_A,
    )
    if not return_A:
        return result[:num_tokens]
    gathered_q, gathered_s, out = result
    if kind == "mxfp8":
        gathered_a = _dequantize_blockwise(gathered_q, gathered_s, 32)
    elif kind == "block_fp8":
        gathered_a = _dequantize_blockwise(gathered_q, gathered_s, 128)
    elif kind == "mxfp4":
        gathered_a = _dequantize_e2m1(gathered_q, gathered_s)
    else:
        gathered_a = (gathered_q.to(torch.float32) * gathered_s.to(torch.float32)).to(
            torch.bfloat16
        )
    return gathered_a[:num_tokens], out[:num_tokens]


def _sp_padding(x: torch.Tensor) -> torch.Tensor:
    sp_pad = (-x.shape[0]) % get_tensor_model_parallel_world_size()
    return F.pad(x, (0, 0, 0, sp_pad)) if sp_pad else x


def bf16_gemm_reduce_scatter(linear: LinearBase, x: torch.Tensor) -> torch.Tensor:
    from deep_symm import async_tp

    out = async_tp.fused_matmul_reduce_scatter(
        _sp_padding(x).contiguous(),
        linear.weight.t(),
        "sum",
        0,
        get_tp_group().device_group.group_name,
    )
    bias = linear_bias(linear)
    return out + bias if bias is not None else out


def quant_gemm_reduce_scatter(linear: LinearBase, x: torch.Tensor) -> torch.Tensor:
    from deep_symm import async_tp

    a_q, b_q, a_scale, b_scale, recipe_a, recipe_b, _ = prepare_scaled_inputs(
        linear, _sp_padding(x)
    )
    output_shape = [a_q.shape[0], b_q.shape[1]]
    return async_tp.fused_scaled_matmul_v2_reduce_scatter(
        a_q,
        b_q,
        a_scale,
        b_scale,
        recipe_a,
        recipe_b,
        "sum",
        0,
        0,
        get_tp_group().device_group.group_name,
        output_shape,
        row_parallel_bias(linear),
        None,
        torch.bfloat16,
        False,
    )

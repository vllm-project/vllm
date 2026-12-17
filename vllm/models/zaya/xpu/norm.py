# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA residual scaling and RMS normalization on XPU."""

import torch
from torch import nn

from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _scaled_residual_rms_norm_kernel(
    x_ptr,
    residual_ptr,
    x_bias_ptr,
    x_scale_ptr,
    residual_bias_ptr,
    residual_scale_ptr,
    weight_ptr,
    out_ptr,
    residual_out_ptr,
    eps,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STRIDE_X: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x_bias = tl.load(x_bias_ptr + cols, mask=mask)
    x_scale = tl.load(x_scale_ptr + cols, mask=mask)
    residual_bias = tl.load(residual_bias_ptr + cols, mask=mask)
    residual_scale = tl.load(residual_scale_ptr + cols, mask=mask)
    weight = tl.load(weight_ptr + cols, mask=mask)
    x = tl.load(x_ptr + row * STRIDE_X + cols, mask=mask, other=0.0).to(tl.float32)
    residual = tl.load(residual_ptr + row * N + cols, mask=mask, other=0.0)
    residual = (x + x_bias) * x_scale + (residual + residual_bias) * residual_scale
    tl.store(residual_out_ptr + row * N + cols, residual, mask=mask)
    # RMSNorm of the residual in the model dtype, like RMSNorm on its cast
    x = residual.to(weight.dtype).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / N + eps)
    out = (x * inv).to(weight.dtype).to(tl.float32) * weight.to(tl.float32)
    out = out.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * N + cols, out, mask=mask)


def _scaled_residual_rms_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    params: list[torch.Tensor],
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens, hidden_size = residual.shape
    out = residual.new_empty(num_tokens, hidden_size, dtype=hidden_states.dtype)
    residual_out = torch.empty_like(residual)
    if num_tokens:
        _scaled_residual_rms_norm_kernel[(num_tokens,)](
            hidden_states,
            residual,
            *params,
            out,
            residual_out,
            eps,
            N=hidden_size,
            BLOCK_N=triton.next_power_of_2(hidden_size),
            STRIDE_X=hidden_states.stride(0),
            num_warps=16,
        )
    return out, residual_out


def _zaya_scaled_residual_rms_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    hidden_states_bias: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    residual_bias: torch.Tensor,
    residual_scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    params = [hidden_states_bias, hidden_states_scale, residual_bias, residual_scale]
    return _scaled_residual_rms_norm(hidden_states, residual, [*params, weight], eps)


def _zaya_scaled_residual_rms_norm_fake(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    *args,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(hidden_states), torch.empty_like(residual)


direct_register_custom_op(
    op_name="zaya_scaled_residual_rms_norm_xpu",
    op_func=_zaya_scaled_residual_rms_norm,
    fake_impl=_zaya_scaled_residual_rms_norm_fake,
)


class ZayaResidualScaling(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_states_scale = nn.Parameter(torch.ones(hidden_size))
        self.hidden_states_bias = nn.Parameter(torch.zeros(hidden_size))
        self.residual_scale = nn.Parameter(torch.ones(hidden_size))
        self.residual_bias = nn.Parameter(torch.zeros(hidden_size))

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        norm: RMSNorm,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The new fp32 residual `(hidden_states + b) * s + (residual + b') * s'`
        and its RMS norm in the model dtype, in one kernel."""
        args = (
            hidden_states,
            residual,
            self.hidden_states_bias,
            self.hidden_states_scale,
            self.residual_bias,
            self.residual_scale,
            norm.weight,
            norm.variance_epsilon,
        )
        return torch.ops.vllm.zaya_scaled_residual_rms_norm_xpu(*args)

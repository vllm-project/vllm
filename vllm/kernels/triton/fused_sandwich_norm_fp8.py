# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.triton_utils import tl, triton

_FP8_FNUZ_MAX = 224.0
_FP8_FNUZ_MIN_SCALE = 1.0 / (_FP8_FNUZ_MAX * 512.0)


@triton.jit
def _fused_sandwich_norm_fp8_kernel(
    x_ptr,
    residual_ptr,
    post_w_ptr,
    pre_w_ptr,
    res_out_ptr,
    q_out_ptr,
    scale_out_ptr,
    stride_x,
    stride_r,
    stride_ro,
    stride_q,
    hidden_size: tl.constexpr,
    block_h: tl.constexpr,
    post_eps,
    pre_eps,
    fp8_max: tl.constexpr,
    min_scale: tl.constexpr,
    evict_first: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, block_h)
    mask = cols < hidden_size
    inv_h: tl.constexpr = 1.0 / hidden_size
    inv_fp8_max: tl.constexpr = 1.0 / fp8_max
    ev: tl.constexpr = "evict_first" if evict_first else ""

    x = tl.load(
        x_ptr + row * stride_x + cols, mask=mask, other=0.0, eviction_policy=ev
    ).to(tl.float32)
    r = tl.load(
        residual_ptr + row * stride_r + cols, mask=mask, other=0.0, eviction_policy=ev
    ).to(tl.float32)
    pw = tl.load(post_w_ptr + cols, mask=mask, other=0.0).to(tl.float32) + 1.0
    nw = tl.load(pre_w_ptr + cols, mask=mask, other=0.0).to(tl.float32) + 1.0

    inv_rms1 = tl.rsqrt(tl.sum(x * x, axis=0) * inv_h + post_eps)
    res_out = (r + (x * inv_rms1) * pw).to(tl.bfloat16)
    tl.store(
        res_out_ptr + row * stride_ro + cols,
        res_out,
        mask=mask,
        eviction_policy=ev,
    )

    res_f32 = res_out.to(tl.float32)
    inv_rms2 = tl.rsqrt(tl.sum(res_f32 * res_f32, axis=0) * inv_h + pre_eps)
    pre_norm = ((res_f32 * inv_rms2) * nw).to(tl.bfloat16).to(tl.float32)

    amax = tl.max(tl.abs(pre_norm), axis=0)
    scale = tl.maximum(amax * inv_fp8_max, min_scale)
    tl.store(scale_out_ptr + row, scale)
    q = (pre_norm * (1.0 / scale)).to(q_out_ptr.dtype.element_ty)
    tl.store(
        q_out_ptr + row * stride_q + cols,
        q,
        mask=mask,
        eviction_policy=ev,
    )


def fused_sandwich_norm_fp8(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    quant_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens, hidden_size = x.shape
    res_out = torch.empty_like(x)
    q_out = torch.empty_like(x, dtype=quant_dtype)
    scale_out = torch.empty((num_tokens, 1), device=x.device, dtype=torch.float32)
    if num_tokens == 0:
        return q_out, scale_out, res_out

    block_h = triton.next_power_of_2(hidden_size)
    _fused_sandwich_norm_fp8_kernel[(num_tokens,)](
        x,
        residual,
        post_weight,
        pre_weight,
        res_out,
        q_out,
        scale_out,
        x.stride(0),
        residual.stride(0),
        res_out.stride(0),
        q_out.stride(0),
        hidden_size=hidden_size,
        block_h=block_h,
        post_eps=post_eps,
        pre_eps=pre_eps,
        fp8_max=_FP8_FNUZ_MAX,
        min_scale=_FP8_FNUZ_MIN_SCALE,
        evict_first=num_tokens > 128,
        num_warps=8,
    )
    return q_out, scale_out, res_out

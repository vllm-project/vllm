# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _gemma_rms_norm(x, w, eps, HIDDEN_SIZE: tl.constexpr):
    x = x.to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / HIDDEN_SIZE
    rrms = tl.rsqrt(mean_sq + eps)
    w = w.to(tl.float32) + 1.0
    return (x * rrms) * w


@triton.jit
def _fused_sandwich_norm_kernel(
    x_ptr,
    x_stride,
    res_ptr,
    res_stride,
    post_w_ptr,
    pre_w_ptr,
    post_eps,
    pre_eps,
    out_ptr,
    res_out_ptr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    off = tl.arange(0, BLOCK_SIZE)
    mask = off < HIDDEN_SIZE
    dtype = out_ptr.dtype.element_ty

    x = tl.load(x_ptr + row * x_stride + off, mask=mask, other=0.0)
    post_w = tl.load(post_w_ptr + off, mask=mask, other=0.0)
    post = _gemma_rms_norm(x, post_w, post_eps, HIDDEN_SIZE).to(dtype)

    res = tl.load(res_ptr + row * res_stride + off, mask=mask, other=0.0)
    res = (res.to(tl.float32) + post.to(tl.float32)).to(dtype)
    tl.store(res_out_ptr + row * HIDDEN_SIZE + off, res, mask=mask)

    pre_w = tl.load(pre_w_ptr + off, mask=mask, other=0.0)
    pre = _gemma_rms_norm(res, pre_w, pre_eps, HIDDEN_SIZE)
    tl.store(out_ptr + row * HIDDEN_SIZE + off, pre, mask=mask)


def fused_sandwich_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    post_eps: float,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns `(pre_norm(residual + post_norm(x)), residual + post_norm(x))`.

    Both norms are Gemma-style RMSNorm (scale by `1 + weight`), and each row
    is read once: one program holds the whole row in registers.
    """
    assert x.dim() == 2 and x.stride(1) == 1 and residual.stride(1) == 1
    n, h = x.shape
    out = torch.empty((n, h), dtype=x.dtype, device=x.device)
    residual_out = torch.empty_like(out)
    block_size = triton.next_power_of_2(h)
    _fused_sandwich_norm_kernel[(n,)](
        x,
        x.stride(0),
        residual,
        residual.stride(0),
        post_weight,
        pre_weight,
        post_eps,
        pre_eps,
        out,
        residual_out,
        h,
        block_size,
        num_warps=min(max(block_size // 512, 4), 16),
    )
    return out, residual_out

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fused optional LayerScale + residual-add + LayerNorm Triton kernel."""

import torch

from vllm.triton_utils import tl, triton

MAX_FUSED_LAYER_NORM_SIZE = 16384


# Grid is (num_rows,) with no runtime row-count scalar, so dynamic token/patch
# counts never trigger recompilation or break encoder CUDA graph capture.
# Optional pointers (res_ptr, scale_ptr, w_ptr, b_ptr) accept None directly
# and specialize at compile time.
@triton.jit
def _fused_add_layer_norm_kernel(
    x_ptr,
    res_ptr,
    scale_ptr,
    normed_ptr,
    res_out_ptr,
    w_ptr,
    b_ptr,
    eps,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    offs = row * N + cols

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    if res_ptr is not None or scale_ptr is not None:
        s = x.to(tl.float32)
        if scale_ptr is not None:
            s *= tl.load(scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        if res_ptr is not None:
            s += tl.load(res_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        # Round back to storage dtype before normalizing to match eager numerics.
        x = s.to(x_ptr.dtype.element_ty)
        tl.store(res_out_ptr + offs, x, mask=mask)

    xf = x.to(tl.float32)
    mean = tl.sum(xf, axis=0) / N
    xc = tl.where(mask, xf - mean, 0.0)
    rstd = tl.rsqrt(tl.sum(xc * xc, axis=0) / N + eps)

    y = xc * rstd
    if w_ptr is not None:
        y *= tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if b_ptr is not None:
        y += tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(normed_ptr + offs, y.to(normed_ptr.dtype.element_ty), mask=mask)


def fused_add_layer_norm(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
    scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused optional LayerScale + residual-add + LayerNorm over the last dim."""
    orig_shape = x.shape
    N = orig_shape[-1]
    assert N <= MAX_FUSED_LAYER_NORM_SIZE, f"hidden_size={N} exceeds limit"
    if residual is not None:
        assert residual.shape == orig_shape and residual.dtype == x.dtype

    x_2d = x.contiguous().view(-1, N)
    num_rows = x_2d.shape[0]
    res_2d = residual.contiguous().view(-1, N) if residual is not None else None

    normed = torch.empty_like(x_2d)
    write_res_out = residual is not None or scale is not None
    res_out = torch.empty_like(x_2d) if write_res_out else None

    if num_rows > 0:
        num_warps = 8 if N >= 3072 else (4 if N >= 512 else 2)
        _fused_add_layer_norm_kernel[(num_rows,)](
            x_2d,
            res_2d,
            scale.contiguous() if scale is not None else None,
            normed,
            res_out,
            weight.contiguous() if weight is not None else None,
            bias.contiguous() if bias is not None else None,
            eps,
            N=N,
            BLOCK_N=triton.next_power_of_2(N),
            num_warps=num_warps,
        )
    return (
        normed.view(orig_shape),
        res_out.view(orig_shape) if res_out is not None else x,
    )

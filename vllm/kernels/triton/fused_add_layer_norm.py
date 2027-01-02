# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fused optional LayerScale + residual-add + LayerNorm Triton kernel."""

import torch

from vllm.triton_utils import tl, triton

MAX_FUSED_LAYER_NORM_SIZE = 16384
_PACK_SHORT_MAX_BLOCK_N = 512
_PACK_SHORT_MIN_ROWS = 1024
_PACK_TARGET_ELEMS = 2048


# Grid is (num_rows,) with no runtime row-count scalar, so dynamic token/patch
# counts never trigger recompilation or break encoder CUDA graph capture.
# Optional 1D pointers (scale_ptr, w_ptr, b_ptr) accept None directly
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

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if scale_ptr is not None:
        x *= tl.load(scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    x += tl.load(res_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # Round back to storage dtype before normalizing to match eager numerics.
    res = x.to(x_ptr.dtype.element_ty)
    tl.store(res_out_ptr + offs, res, mask=mask)

    xf = res.to(tl.float32)
    mean = tl.sum(xf, axis=0) / N
    xc = tl.where(mask, xf - mean, 0.0)
    rstd = tl.rsqrt(tl.sum(xc * xc, axis=0) / N + eps)

    y = xc * rstd
    if w_ptr is not None:
        y *= tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if b_ptr is not None:
        y += tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(normed_ptr + offs, y.to(normed_ptr.dtype.element_ty), mask=mask)


# Pack BLOCK_M short rows per CTA so each block amortizes launch overhead and
# reuses 1D scale/weight/bias vectors across rows in registers. num_rows is
# left unspecialized so dynamic token/patch counts do not trigger recompilation.
@triton.jit(do_not_specialize=("num_rows",))
def _fused_add_layer_norm_packed_kernel(
    x_ptr,
    res_ptr,
    scale_ptr,
    normed_ptr,
    res_out_ptr,
    w_ptr,
    b_ptr,
    eps,
    num_rows,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    row_mask = rows < num_rows
    col_mask = cols < N
    mask = row_mask[:, None] & col_mask[None, :]
    offs = rows[:, None] * N + cols[None, :]

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if scale_ptr is not None:
        scale = tl.load(scale_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        x *= scale[None, :]
    x += tl.load(res_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # Round back to storage dtype before normalizing to match eager numerics.
    res = x.to(x_ptr.dtype.element_ty)
    tl.store(res_out_ptr + offs, res, mask=mask)

    xf = res.to(tl.float32)
    mean = tl.sum(xf, axis=1) / N
    xc = tl.where(mask, xf - mean[:, None], 0.0)
    rstd = tl.rsqrt(tl.sum(xc * xc, axis=1) / N + eps)

    y = xc * rstd[:, None]
    if w_ptr is not None:
        w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        y *= w[None, :]
    if b_ptr is not None:
        b = tl.load(b_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        y += b[None, :]
    tl.store(normed_ptr + offs, y.to(normed_ptr.dtype.element_ty), mask=mask)


def fused_add_layer_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
    scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused optional LayerScale + residual-add + LayerNorm over the last dim."""
    orig_shape = x.shape
    N = orig_shape[-1]
    assert N <= MAX_FUSED_LAYER_NORM_SIZE, f"hidden_size={N} exceeds limit"
    assert residual.shape == orig_shape and residual.dtype == x.dtype

    x_2d = x.contiguous().view(-1, N)
    res_2d = residual.contiguous().view(-1, N)
    normed = torch.empty_like(x_2d)
    res_out = torch.empty_like(x_2d)
    num_rows = x_2d.shape[0]
    if num_rows == 0:
        return normed.view(orig_shape), res_out.view(orig_shape)

    block_n = triton.next_power_of_2(N)
    if block_n <= _PACK_SHORT_MAX_BLOCK_N and num_rows >= _PACK_SHORT_MIN_ROWS:
        tile_n = max(16, block_n)
        block_m = max(1, _PACK_TARGET_ELEMS // tile_n)
        _fused_add_layer_norm_packed_kernel[(triton.cdiv(num_rows, block_m),)](
            x_2d,
            res_2d,
            scale,
            normed,
            res_out,
            weight,
            bias,
            eps,
            num_rows,
            N=N,
            BLOCK_M=block_m,
            BLOCK_N=tile_n,
            num_warps=4,
        )
    else:
        _fused_add_layer_norm_kernel[(num_rows,)](
            x_2d,
            res_2d,
            scale,
            normed,
            res_out,
            weight,
            bias,
            eps,
            N=N,
            BLOCK_N=block_n,
            num_warps=8 if N >= 3072 else (4 if N >= 512 else 2),
        )
    return normed.view(orig_shape), res_out.view(orig_shape)

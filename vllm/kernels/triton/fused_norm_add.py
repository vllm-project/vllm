# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused RMSNorm + residual-add kernels, bitwise equal to the batch-invariant ops."""

import torch
from torch import Tensor

from vllm.triton_utils import tl, triton


@triton.jit
def _inv_rms(x_ptr, n_cols, eps, H: tl.constexpr):
    # Same reduction as rms_norm_batch_invariant: 1024-wide blocks, 4 warps.
    sum_sq = tl.zeros([1], dtype=tl.float32)
    for k in tl.static_range((H + 1023) // 1024):
        idx = k * 1024 + tl.arange(0, 1024)
        mask = idx < H
        x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        sum_sq += tl.sum(tl.where(mask, x * x, 0.0))
    return 1.0 / tl.sqrt(sum_sq / n_cols + eps)


@triton.jit
def _block_reduce(acc):
    # cub::BlockReduce<float, 1024>: pairwise within a warp, then warp by warp.
    a, b = tl.split(tl.reshape(acc, [512, 2]))
    a, b = tl.split(tl.reshape(a + b, [256, 2]))
    a, b = tl.split(tl.reshape(a + b, [128, 2]))
    a, b = tl.split(tl.reshape(a + b, [64, 2]))
    a, b = tl.split(tl.reshape(a + b, [32, 2]))
    warp_sums = a + b
    warp = tl.arange(0, 32)
    total = tl.sum(tl.where(warp == 0, warp_sums, 0.0))
    for i in tl.static_range(1, 32):
        total += tl.sum(tl.where(warp == i, warp_sums, 0.0))
    return total


@triton.jit
def _norm_add_norm_kernel(
    x_ptr, res_ptr, out_ptr, w_ptr, w2_ptr, x_stride, res_stride, n_cols, eps,
    H: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    x_ptr += row * x_stride
    res_ptr += row * res_stride
    out_ptr += row * H
    dtype = x_ptr.dtype.element_ty
    inv_rms = _inv_rms(x_ptr, n_cols, eps, H)

    # One partial sum per thread of the 1024-thread fused_add_rms_norm block.
    acc = tl.zeros([1024], dtype=tl.float32)
    for k in tl.static_range((H + 1023) // 1024):
        idx = k * 1024 + tl.arange(0, 1024)
        mask = idx < H
        x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + idx, mask=mask, other=1.0).to(tl.float32)
        res = tl.load(res_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        res = ((x * inv_rms * w).to(dtype).to(tl.float32) + res).to(dtype)
        tl.store(res_ptr + idx, res, mask=mask)
        res = res.to(tl.float32)
        acc = tl.where(mask, acc + res * res, acc)

    # float64 gives the IEEE division of the C++ kernel; fp32 `/` is approximate.
    variance = (_block_reduce(acc).to(tl.float64) / H).to(tl.float32) + eps
    scale = tl.rsqrt(variance)
    tl.debug_barrier()
    for k in tl.static_range((H + 1023) // 1024):
        idx = k * 1024 + tl.arange(0, 1024)
        mask = idx < H
        res = tl.load(res_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w2_ptr + idx, mask=mask, other=1.0).to(tl.float32)
        tl.store(out_ptr + idx, (res * scale * w).to(dtype), mask=mask)


@triton.jit
def _norm_add_scale_kernel(
    x_ptr, res_ptr, out_ptr, w_ptr, scale_ptr, x_stride, res_stride, n_cols, eps,
    H: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    x_ptr += row * x_stride
    res_ptr += row * res_stride
    out_ptr += row * H
    dtype = x_ptr.dtype.element_ty
    inv_rms = _inv_rms(x_ptr, n_cols, eps, H)
    scale = tl.load(scale_ptr).to(tl.float32)
    for k in tl.static_range((H + 1023) // 1024):
        idx = k * 1024 + tl.arange(0, 1024)
        mask = idx < H
        x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + idx, mask=mask, other=1.0).to(tl.float32)
        res = tl.load(res_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        out = ((x * inv_rms * w).to(dtype).to(tl.float32) + res).to(dtype)
        tl.store(out_ptr + idx, (out.to(tl.float32) * scale).to(dtype), mask=mask)


def _rows(x: Tensor, residual: Tensor, *weights: Tensor) -> tuple[Tensor, Tensor]:
    assert residual.shape == x.shape
    assert all(t.dtype == torch.bfloat16 for t in (x, residual, *weights))
    assert all(w.shape == x.shape[-1:] and w.is_contiguous() for w in weights)
    x, residual = x.reshape(-1, x.shape[-1]), residual.view(-1, x.shape[-1])
    assert x.stride(1) == residual.stride(1) == 1
    return x, residual


def fused_norm_add_norm(
    x: Tensor, residual: Tensor, weight: Tensor, add_weight: Tensor, eps: float
) -> tuple[Tensor, Tensor]:
    """`norm_2(norm_1(x) + residual)`; `residual` becomes the sum, in place."""
    x2d, res2d = _rows(x, residual, weight, add_weight)
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _norm_add_norm_kernel[(x2d.shape[0],)](
        x2d, res2d, out, weight, add_weight, x2d.stride(0), res2d.stride(0),
        x2d.shape[1], eps, H=x2d.shape[1], num_warps=4,
    )  # fmt: skip
    return out, residual


def fused_norm_add_scale(
    x: Tensor, residual: Tensor, weight: Tensor, scale: Tensor, eps: float
) -> Tensor:
    """`(norm(x) + residual) * scale` for a one-element `scale`."""
    assert scale.dtype == torch.bfloat16 and scale.numel() == 1
    x2d, res2d = _rows(x, residual, weight)
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _norm_add_scale_kernel[(x2d.shape[0],)](
        x2d, res2d, out, weight, scale, x2d.stride(0), res2d.stride(0), x2d.shape[1],
        eps, H=x2d.shape[1], num_warps=4,
    )  # fmt: skip
    return out

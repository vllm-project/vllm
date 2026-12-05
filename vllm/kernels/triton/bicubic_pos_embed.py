# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused separable 2-D bicubic-antialias positional embedding interpolation."""

import math

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit
def _cubic_weight(x):
    """Catmull-Rom cubic kernel (a = -0.5) matching PyTorch bicubic AA."""
    ax = tl.abs(x)
    w_lt1 = (1.5 * ax - 2.5) * ax * ax + 1.0
    w_lt2 = ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
    return tl.where(ax < 1.0, w_lt1, tl.where(ax < 2.0, w_lt2, 0.0))


@triton.jit
def _bicubic_aa_1d(
    base_ptr,
    step_stride,
    c_offs,
    c_mask,
    out_idx,
    src_size,
    tgt_size,
    BLOCK_C: tl.constexpr,
):
    """1-D bicubic-AA reduction along a single axis (`align_corners=False`)."""
    scale = tl.cast(src_size, tl.float32) / tl.cast(tgt_size, tl.float32)
    invscale = tl.where(scale >= 1.0, 1.0 / scale, 1.0)
    support = tl.where(scale >= 1.0, 2.0 * scale, 2.0)

    center = scale * (out_idx.to(tl.float32) + 0.5)
    lo_f = center - support + 0.5
    hi_f = center + support + 0.5
    lo = tl.where(lo_f > 0.0, lo_f.to(tl.int32), 0)
    hi = tl.minimum(hi_f.to(tl.int32), src_size)

    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    w_sum = 0.0
    for i in range(lo, hi):
        w = _cubic_weight((i + 0.5 - center) * invscale)
        w_sum += w
        row_ptr = base_ptr + tl.cast(i, tl.int64) * step_stride + c_offs
        acc += w * tl.load(row_ptr, mask=c_mask, other=0.0).to(tl.float32)

    return acc * tl.where(w_sum != 0.0, 1.0 / w_sum, 0.0)


@triton.jit
def _bicubic_aa_horiz_kernel(
    in_ptr,
    tmp_ptr,
    src_size,
    tgt_size,
    dim,
    in_stride_row,
    HAS_CLS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Horizontal pass of separable 2-D bicubic-AA interpolation in NHWC."""
    pid_pix = tl.program_id(0)
    ih = pid_pix // tgt_size
    ow = pid_pix % tgt_size

    c_offs = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < dim

    cls_offset = 1 if HAS_CLS else 0
    row_base = (cls_offset + ih.to(tl.int64) * src_size) * in_stride_row
    val = _bicubic_aa_1d(
        in_ptr + row_base,
        in_stride_row,
        c_offs,
        c_mask,
        ow,
        src_size,
        tgt_size,
        BLOCK_C,
    )
    tl.store(tmp_ptr + pid_pix.to(tl.int64) * dim + c_offs, val, mask=c_mask)


@triton.jit
def _bicubic_aa_vert_kernel(
    cls_ptr,
    tmp_ptr,
    out_ptr,
    src_size,
    tgt_size,
    dim,
    HAS_CLS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Vertical pass of separable 2-D bicubic-AA interpolation (+ optional CLS)."""
    pid_tok = tl.program_id(0).to(tl.int64)
    c_offs = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < dim

    if HAS_CLS:
        if pid_tok == 0:
            cls_val = tl.load(cls_ptr + c_offs, mask=c_mask, other=0.0)
            tl.store(out_ptr + c_offs, cls_val, mask=c_mask)
            return
        patch_idx = (pid_tok - 1).to(tl.int32)
    else:
        patch_idx = pid_tok.to(tl.int32)

    oh = patch_idx // tgt_size
    ow = patch_idx % tgt_size

    row_stride = tl.cast(tgt_size, tl.int64) * dim
    val = _bicubic_aa_1d(
        tmp_ptr + ow.to(tl.int64) * dim,
        row_stride,
        c_offs,
        c_mask,
        oh,
        src_size,
        tgt_size,
        BLOCK_C,
    )
    tl.store(
        out_ptr + pid_tok * dim + c_offs,
        val.to(out_ptr.dtype.element_ty),
        mask=c_mask,
    )


def _select_block_and_warps(dim: int, num_pixels: int) -> tuple[int, int]:
    if num_pixels < 512:
        block_c = max(64, min(256, triton.next_power_of_2(dim)))
        return block_c, 4
    block_c = max(128, min(1024, triton.next_power_of_2(dim)))
    return block_c, 8 if block_c >= 512 else 4


def interpolate_bicubic_aa_2d(
    src_2d: torch.Tensor,
    src_size: int,
    tgt_grid: int,
    has_cls: bool,
) -> torch.Tensor:
    """Fused 2-D bicubic-AA interpolation for square grids (with optional CLS)."""
    if src_2d.stride(-1) != 1:
        src_2d = src_2d.contiguous()
    dim = src_2d.size(-1)
    tmp = torch.empty(
        (src_size, tgt_grid, dim), dtype=torch.float32, device=src_2d.device
    )
    out_tokens = tgt_grid * tgt_grid + (1 if has_cls else 0)
    out_shape = (1, out_tokens, dim) if has_cls else (1, tgt_grid, tgt_grid, dim)
    out = torch.empty(out_shape, dtype=src_2d.dtype, device=src_2d.device)

    block_c_h, warps_h = _select_block_and_warps(dim, src_size * tgt_grid)
    block_c_v, warps_v = _select_block_and_warps(dim, out_tokens)

    _bicubic_aa_horiz_kernel[(src_size * tgt_grid, triton.cdiv(dim, block_c_h))](
        src_2d,
        tmp,
        src_size,
        tgt_grid,
        dim,
        src_2d.stride(0),
        HAS_CLS=has_cls,
        BLOCK_C=block_c_h,
        num_warps=warps_h,
    )
    _bicubic_aa_vert_kernel[(out_tokens, triton.cdiv(dim, block_c_v))](
        src_2d,
        tmp,
        out,
        src_size,
        tgt_grid,
        dim,
        HAS_CLS=has_cls,
        BLOCK_C=block_c_v,
        num_warps=warps_v,
    )
    return out


def triton_interpolate_abs_pos(
    abs_pos: torch.Tensor, tgt_grid: int
) -> torch.Tensor | None:
    """Interpolate NHWC `(1, H, W, C)` or CLS-prefixed `(1?, src^2+1, C)` embeddings.

    Returns `None` when inputs are ineligible for the Triton kernel.
    """
    if (
        not HAS_TRITON
        or not abs_pos.is_cuda
        or abs_pos.dtype not in _SUPPORTED_DTYPES
        or tgt_grid <= 0
        or abs_pos.size(-1) <= 0
        or (torch.is_grad_enabled() and abs_pos.requires_grad)
    ):
        return None

    if abs_pos.ndim == 4:
        if abs_pos.shape[0] != 1 or abs_pos.shape[1] != abs_pos.shape[2]:
            return None
        src_size = abs_pos.shape[1]
        if src_size <= 0:
            return None
        src_2d = abs_pos.reshape(src_size * src_size, abs_pos.shape[3])
        return interpolate_bicubic_aa_2d(src_2d, src_size, tgt_grid, False)

    abs_pos_2d = abs_pos.squeeze(0)
    if abs_pos_2d.ndim != 2 or abs_pos_2d.shape[0] <= 1:
        return None
    num_patches = abs_pos_2d.shape[0] - 1
    src_size = int(math.sqrt(num_patches))
    if src_size <= 0 or src_size * src_size != num_patches:
        return None
    return interpolate_bicubic_aa_2d(abs_pos_2d, src_size, tgt_grid, True)

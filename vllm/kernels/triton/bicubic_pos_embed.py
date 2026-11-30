# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused separable 2-D bicubic-antialias positional embedding interpolation."""

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import (
    direct_register_custom_op,
    eager_bypass_custom_op,
)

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
    scale,
    invscale,
    support,
    BLOCK_C: tl.constexpr,
):
    """1-D bicubic-AA reduction along a single axis (`align_corners=False`)."""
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


@triton.jit(
    do_not_specialize=[
        "src_size",
        "tgt_size",
        "dim",
        "in_stride_row",
        "scale",
        "invscale",
        "support",
    ]
)
def _bicubic_aa_horiz_kernel(
    in_ptr,
    tmp_ptr,
    src_size,
    tgt_size,
    dim,
    in_stride_row,
    scale,
    invscale,
    support,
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
        scale,
        invscale,
        support,
        BLOCK_C,
    )
    tl.store(tmp_ptr + pid_pix.to(tl.int64) * dim + c_offs, val, mask=c_mask)


@triton.jit(
    do_not_specialize=[
        "src_size",
        "tgt_size",
        "dim",
        "scale",
        "invscale",
        "support",
    ]
)
def _bicubic_aa_vert_kernel(
    cls_ptr,
    tmp_ptr,
    out_ptr,
    src_size,
    tgt_size,
    dim,
    scale,
    invscale,
    support,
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
        scale,
        invscale,
        support,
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


def can_use_triton_bicubic_aa(
    tensor: torch.Tensor, src_size: int, tgt_grid: int
) -> bool:
    """Return whether `tensor` is eligible for the fused Triton bicubic-AA path."""
    return (
        HAS_TRITON
        and tensor.is_cuda
        and tensor.dtype in _SUPPORTED_DTYPES
        and src_size > 0
        and tgt_grid > 0
        and tensor.size(-1) > 0
        and not (torch.is_grad_enabled() and tensor.requires_grad)
    )


def _bicubic_aa_2d_impl(
    src_2d: torch.Tensor,
    src_size: int,
    tgt_grid: int,
    has_cls: bool,
) -> torch.Tensor:
    if src_2d.stride(-1) != 1:
        src_2d = src_2d.contiguous()
    dim = src_2d.size(-1)
    tmp = torch.empty(
        (src_size, tgt_grid, dim), dtype=torch.float32, device=src_2d.device
    )
    out_tokens = tgt_grid * tgt_grid + (1 if has_cls else 0)
    out_shape = (1, out_tokens, dim) if has_cls else (1, tgt_grid, tgt_grid, dim)
    out = torch.empty(out_shape, dtype=src_2d.dtype, device=src_2d.device)

    scale = float(src_size) / float(tgt_grid)
    invscale, support = (1.0 / scale, 2.0 * scale) if scale >= 1.0 else (1.0, 2.0)

    block_c_h, warps_h = _select_block_and_warps(dim, src_size * tgt_grid)
    block_c_v, warps_v = _select_block_and_warps(dim, out_tokens)

    _bicubic_aa_horiz_kernel[(src_size * tgt_grid, triton.cdiv(dim, block_c_h))](
        src_2d,
        tmp,
        src_size,
        tgt_grid,
        dim,
        src_2d.stride(0),
        scale,
        invscale,
        support,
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
        scale,
        invscale,
        support,
        HAS_CLS=has_cls,
        BLOCK_C=block_c_v,
        num_warps=warps_v,
    )
    return out


def _bicubic_aa_2d_fake(
    src_2d: torch.Tensor,
    src_size: int,
    tgt_grid: int,
    has_cls: bool,
) -> torch.Tensor:
    dim = src_2d.size(-1)
    out_shape = (
        (1, tgt_grid * tgt_grid + 1, dim) if has_cls else (1, tgt_grid, tgt_grid, dim)
    )
    return src_2d.new_empty(out_shape)


direct_register_custom_op(
    op_name="interpolate_bicubic_aa_2d",
    op_func=_bicubic_aa_2d_impl,
    fake_impl=_bicubic_aa_2d_fake,
)
_interpolate_bicubic_aa_2d_op = eager_bypass_custom_op(
    "interpolate_bicubic_aa_2d", _bicubic_aa_2d_impl
)


def interpolate_bicubic_aa_2d(
    src_2d: torch.Tensor,
    src_size: int,
    tgt_grid: int,
    has_cls: bool,
) -> torch.Tensor:
    """Fused 2-D bicubic-AA interpolation for square grids (with optional CLS)."""
    return _interpolate_bicubic_aa_2d_op(src_2d, src_size, tgt_grid, has_cls)

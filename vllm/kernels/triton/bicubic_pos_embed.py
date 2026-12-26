# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused separable 2-D bicubic-antialias positional embedding interpolation."""

import torch

from vllm.triton_utils import tl, triton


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
    src_w,
    tgt_w,
    dim,
    in_stride_row,
    num_prefix_tokens,
    BLOCK_C: tl.constexpr,
):
    """Horizontal pass of separable 2-D bicubic-AA interpolation in NHWC."""
    pid_pix = tl.program_id(0)
    ih = pid_pix // tgt_w
    ow = pid_pix % tgt_w

    c_offs = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < dim

    row_base = (
        tl.cast(num_prefix_tokens, tl.int64) + ih.to(tl.int64) * src_w
    ) * in_stride_row
    val = _bicubic_aa_1d(
        in_ptr + row_base,
        in_stride_row,
        c_offs,
        c_mask,
        ow,
        src_w,
        tgt_w,
        BLOCK_C,
    )
    tl.store(tmp_ptr + pid_pix.to(tl.int64) * dim + c_offs, val, mask=c_mask)


@triton.jit
def _bicubic_aa_vert_kernel(
    prefix_ptr,
    tmp_ptr,
    out_ptr,
    src_h,
    tgt_h,
    tgt_w,
    dim,
    in_stride_row,
    num_prefix_tokens,
    HAS_PREFIX: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Vertical pass of separable 2-D bicubic-AA interpolation (+ prefix copy)."""
    pid_tok = tl.program_id(0).to(tl.int64)
    c_offs = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < dim

    if HAS_PREFIX:
        if pid_tok < num_prefix_tokens:
            prefix_val = tl.load(
                prefix_ptr + pid_tok * in_stride_row + c_offs,
                mask=c_mask,
                other=0.0,
            )
            tl.store(out_ptr + pid_tok * dim + c_offs, prefix_val, mask=c_mask)
            return
        patch_idx = (pid_tok - num_prefix_tokens).to(tl.int32)
    else:
        patch_idx = pid_tok.to(tl.int32)

    oh = patch_idx // tgt_w
    ow = patch_idx % tgt_w

    row_stride = tl.cast(tgt_w, tl.int64) * dim
    val = _bicubic_aa_1d(
        tmp_ptr + ow.to(tl.int64) * dim,
        row_stride,
        c_offs,
        c_mask,
        oh,
        src_h,
        tgt_h,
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
    out: torch.Tensor,
    src_2d: torch.Tensor,
    src_h: int,
    src_w: int,
    tgt_h: int,
    tgt_w: int,
    num_prefix_tokens: int = 0,
) -> None:
    """In-place 2-D bicubic-AA interpolation with optional prefix tokens."""
    if src_2d.stride(-1) != 1:
        src_2d = src_2d.contiguous()
    dim = src_2d.size(-1)
    out_tokens = tgt_h * tgt_w + num_prefix_tokens
    if (
        not out.is_contiguous()
        or out.dtype != src_2d.dtype
        or out.device != src_2d.device
        or out.numel() != out_tokens * dim
    ):
        raise ValueError(
            f"out must be contiguous with {out_tokens * dim} elements, "
            f"dtype={src_2d.dtype}, device={src_2d.device}"
        )

    tmp = torch.empty((src_h, tgt_w, dim), dtype=torch.float32, device=src_2d.device)
    block_c_h, warps_h = _select_block_and_warps(dim, src_h * tgt_w)
    block_c_v, warps_v = _select_block_and_warps(dim, out_tokens)

    _bicubic_aa_horiz_kernel[(src_h * tgt_w, triton.cdiv(dim, block_c_h))](
        src_2d,
        tmp,
        src_w,
        tgt_w,
        dim,
        src_2d.stride(0),
        num_prefix_tokens,
        BLOCK_C=block_c_h,
        num_warps=warps_h,
    )
    _bicubic_aa_vert_kernel[(out_tokens, triton.cdiv(dim, block_c_v))](
        src_2d,
        tmp,
        out,
        src_h,
        tgt_h,
        tgt_w,
        dim,
        src_2d.stride(0),
        num_prefix_tokens,
        HAS_PREFIX=num_prefix_tokens > 0,
        BLOCK_C=block_c_v,
        num_warps=warps_v,
    )

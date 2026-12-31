# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stateless varlen depthwise causal 1-D convolution."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _varlen_causal_conv_fwd(
    x_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    cu_ptr,
    dim,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    seq_start = tl.load(cu_ptr + pid_b).to(tl.int64)
    seq_end = tl.load(cu_ptr + pid_b + 1).to(tl.int64)
    seq_len = seq_end - seq_start
    chunk_start = pid_m * BLOCK_M
    if chunk_start >= seq_len:
        return

    offs_m = chunk_start + tl.arange(0, BLOCK_M)
    mask_m = offs_m < seq_len
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < dim

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if HAS_BIAS:
        bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc += bias[None, :]

    for k in tl.static_range(KERNEL_WIDTH):
        rel = offs_m + (k - (KERNEL_WIDTH - 1))
        in_mask = mask_m[:, None] & (rel >= 0)[:, None] & mask_n[None, :]
        x_offs = (seq_start + rel.to(tl.int64))[:, None] * dim + offs_n[None, :]
        xv = tl.load(x_ptr + x_offs, mask=in_mask, other=0.0).to(tl.float32)
        wv = tl.load(
            w_ptr + offs_n * KERNEL_WIDTH + k,
            mask=mask_n,
            other=0.0,
        ).to(tl.float32)
        acc += xv * wv[None, :]

    out_mask = mask_m[:, None] & mask_n[None, :]
    out_offs = (seq_start + offs_m.to(tl.int64))[:, None] * dim + offs_n[None, :]
    tl.store(
        y_ptr + out_offs,
        acc.to(y_ptr.dtype.element_ty),
        mask=out_mask,
    )


def _select_launch_config(dim: int, max_seqlen: int) -> tuple[int, int, int]:
    # Stage-shape timings on GB10: wider tiles for long projections, narrower
    # blocks for short high-channel sequences.
    if dim <= 128:
        return 8, 128, 4
    if dim >= 1024 and max_seqlen <= 512:
        return 16, 128, 4
    return 32, 256, 8


def varlen_depthwise_causal_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
) -> torch.Tensor:
    """Apply depthwise causal conv1d to packed variable-length sequences.

    Args:
        x: [total_tokens, dim] contiguous tensor.
        weight: [dim, width] contiguous depthwise weights.
        bias: [dim] or None.
        cu_seqlens: [batch + 1] int32 or int64 cumulative sequence lengths on
            device.
        max_seqlen: maximum sequence length, used for launch grid and tuning.

    """
    if x.shape[0] == 0:
        return torch.empty_like(x)
    assert x.is_contiguous() and weight.is_contiguous()
    assert cu_seqlens.dtype in (torch.int32, torch.int64)
    assert cu_seqlens.is_contiguous()
    assert x.device == weight.device == cu_seqlens.device
    assert x.dtype == weight.dtype
    _, dim = x.shape
    width = weight.shape[1]
    assert weight.shape[0] == dim
    if bias is not None:
        assert bias.shape == (dim,)
        assert bias.is_contiguous()
        assert bias.dtype == x.dtype and bias.device == x.device
    y = torch.empty_like(x)
    block_m, block_n, num_warps = _select_launch_config(dim, max_seqlen)
    grid = (
        cu_seqlens.numel() - 1,
        triton.cdiv(max_seqlen, block_m),
        triton.cdiv(dim, block_n),
    )
    _varlen_causal_conv_fwd[grid](
        x,
        weight,
        bias,
        y,
        cu_seqlens,
        dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        KERNEL_WIDTH=width,
        HAS_BIAS=bias is not None,
        num_warps=num_warps,
        num_stages=2,
    )
    return y

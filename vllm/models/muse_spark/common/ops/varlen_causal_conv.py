# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stateless varlen depthwise causal 1-D convolution for Muse Spark audio."""

import torch
import torch.nn.functional as F

from vllm.triton_utils import tl, triton


@triton.jit(
    do_not_specialize=["total_tokens", "num_seqs"],
    do_not_specialize_on_alignment=["cu_ptr"],
)
def _varlen_causal_conv_fwd(
    x_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    cu_ptr,
    total_tokens: tl.int64,
    num_seqs: tl.int32,
    dim: tl.int64,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    t0 = pid_m.to(tl.int64) * BLOCK_M
    offs_m = t0 + tl.arange(0, BLOCK_M).to(tl.int64)
    mask_m = offs_m < total_tokens
    offs_n = pid_n.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    mask_n = offs_n < dim

    # Binary search for the sequence containing t0: cu[lo] <= t0 < cu[lo + 1].
    lo = tl.full((), 0, dtype=tl.int32)
    hi = num_seqs
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if tl.load(cu_ptr + mid).to(tl.int64) <= t0:
            lo = mid
        else:
            hi = mid

    seq_start = tl.load(cu_ptr + lo).to(tl.int64)
    seq_end = tl.load(cu_ptr + lo + 1).to(tl.int64)
    row_seq_start = tl.full((BLOCK_M,), seq_start, dtype=tl.int64)
    tile_end = tl.minimum(t0 + BLOCK_M, total_tokens)
    idx = lo + 1
    while (idx < num_seqs) & (seq_end < tile_end):
        row_seq_start = tl.where(offs_m >= seq_end, seq_end, row_seq_start)
        idx += 1
        seq_end = tl.load(cu_ptr + idx).to(tl.int64)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if HAS_BIAS:
        acc += tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]

    for k in tl.static_range(KERNEL_WIDTH):
        tap_t = offs_m + (k - (KERNEL_WIDTH - 1))
        in_mask = mask_m[:, None] & (tap_t >= row_seq_start)[:, None] & mask_n[None, :]
        xv = tl.load(
            x_ptr + tap_t[:, None] * dim + offs_n[None, :], mask=in_mask, other=0.0
        ).to(tl.float32)
        wv = tl.load(w_ptr + offs_n * KERNEL_WIDTH + k, mask=mask_n, other=0.0).to(
            tl.float32
        )
        acc += xv * wv[None, :]

    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(
        y_ptr + offs_m[:, None] * dim + offs_n[None, :],
        acc.to(y_ptr.dtype.element_ty),
        mask=out_mask,
    )


def _varlen_causal_conv_torch(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    width = weight.shape[1]
    w = weight.float().unsqueeze(1)
    b = None if bias is None else bias.float()
    out = torch.empty_like(x)
    bounds = cu_seqlens.tolist()
    for start, end in zip(bounds[:-1], bounds[1:]):
        if end == start:
            continue
        seg = F.pad(x[start:end].float().T.unsqueeze(0), (width - 1, 0))
        out[start:end] = F.conv1d(seg, w, b, groups=w.shape[0])[0].T.to(x.dtype)
    return out


def varlen_depthwise_causal_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Depthwise causal conv1d on packed `[total_tokens, dim]` sequences."""
    total_tokens, dim = x.shape
    if total_tokens == 0:
        return torch.empty_like(x)

    if not x.is_cuda:
        return _varlen_causal_conv_torch(x, weight, bias, cu_seqlens)

    x = x.contiguous()
    y = torch.empty_like(x)
    if dim <= 128 or (dim >= 1024 and total_tokens <= 4096):
        block_m, block_n, num_warps = 16, 128, 4
    else:
        block_m, block_n, num_warps = 32, 256, 8

    grid = (triton.cdiv(total_tokens, block_m), triton.cdiv(dim, block_n))
    _varlen_causal_conv_fwd[grid](
        x,
        weight.contiguous(),
        bias,
        y,
        cu_seqlens.contiguous(),
        total_tokens,
        cu_seqlens.numel() - 1,
        dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        KERNEL_WIDTH=weight.shape[1],
        HAS_BIAS=bias is not None,
        num_warps=num_warps,
        num_stages=2,
    )
    return y

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nex-N3 iHC fusion with BF16 readout and writeback boundaries.

The tiled pre-stage and fused post-pre kernels are adapted from the SGLang
Triton iHC implementation:
https://github.com/sgl-project/sglang/pull/51646
"""

import torch
import torch.nn.functional as F

from vllm.models.hy_v4.nvidia.triton_ihc import (
    _BLOCK_D,
    _BLOCK_K,
    _ihc_pre_stage1,
    triton_ihc_supported,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["NUM_TOKENS"])
def _ihc_pre_stage1_tiled(
    x_ptr,
    weight_ptr,
    partial_ptr,
    NUM_TOKENS,
    K_TOTAL: tl.constexpr,
    HC_MULT: tl.constexpr,
    HC_POW2: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PARTIAL_STRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    INNER_K: tl.constexpr,
):
    # Share each residual load between the projection and its squared norm.
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    split = tl.program_id(1)
    cols = tl.arange(0, BLOCK_N)
    fragment = tl.arange(0, INNER_K)
    row_mask = rows[:, None] < NUM_TOKENS
    col_mask = cols[None, :] < 2 * HC_MULT
    projection = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    squares = tl.zeros((BLOCK_M, INNER_K), tl.float32)
    for block in range(tl.cdiv(BLOCK_K, INNER_K)):
        ks = split * BLOCK_K + block * INNER_K + fragment
        x = tl.load(
            x_ptr + rows[:, None] * K_TOTAL + ks[None, :],
            mask=row_mask & (ks[None, :] < K_TOTAL),
            other=0.0,
        )
        weights = tl.load(
            weight_ptr + cols[None, :] * K_TOTAL + ks[:, None],
            mask=col_mask & (ks[:, None] < K_TOTAL),
            other=0.0,
        )
        projection = tl.dot(x, weights.to(tl.bfloat16), projection)
        x_f32 = x.to(tl.float32)
        squares += x_f32 * x_f32
    sumsq = tl.sum(squares, axis=1)
    base = partial_ptr + (rows * NUM_SPLITS + split) * PARTIAL_STRIDE
    tl.store(base, sumsq, mask=rows < NUM_TOKENS)
    offsets = tl.where(cols < HC_MULT, cols, HC_POW2 + cols - HC_MULT)
    tl.store(
        base[:, None] + 1 + offsets[None, :],
        projection,
        mask=row_mask & (cols[None, :] < 2 * HC_MULT),
    )


@triton.jit
def _ihc_pre_stage2(
    x_ptr,
    partial_ptr,
    scale_ptr,
    base_ptr,
    output_ptr,
    post_ptr,
    norm_weight_ptr,
    HIDDEN_SIZE: tl.constexpr,
    K_TOTAL: tl.constexpr,
    HC_MULT: tl.constexpr,
    HC_POW2: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    PARTIAL_STRIDE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NORM_EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
    OUTPUT_NORM_EPS: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    hidden_block_idx = tl.program_id(1)
    hc_idx = tl.arange(0, HC_POW2)
    hc_mask = hc_idx < HC_MULT

    partial_row = partial_ptr + token_idx * NUM_SPLITS * PARTIAL_STRIDE
    sum_squares = tl.zeros((), dtype=tl.float32)
    pre_mix = tl.zeros((HC_POW2,), dtype=tl.float32)
    post_mix = tl.zeros((HC_POW2,), dtype=tl.float32)
    for split_idx in tl.static_range(NUM_SPLITS):
        partial = partial_row + split_idx * PARTIAL_STRIDE
        sum_squares += tl.load(partial)
        pre_mix += tl.load(partial + 1 + hc_idx, mask=hc_mask, other=0.0)
        post_mix += tl.load(
            partial + 1 + HC_POW2 + hc_idx,
            mask=hc_mask,
            other=0.0,
        )

    reciprocal_rms = tl.rsqrt(sum_squares / K_TOTAL + NORM_EPS)
    pre_scale = tl.load(scale_ptr)
    post_scale = tl.load(scale_ptr + 1)
    pre_base = tl.load(base_ptr + hc_idx, mask=hc_mask, other=0.0)
    post_base = tl.load(base_ptr + HC_MULT + hc_idx, mask=hc_mask, other=0.0)
    pre = tl.sigmoid(pre_mix * reciprocal_rms * pre_scale + pre_base) + HC_EPS

    if hidden_block_idx == 0:
        post = 2.0 * tl.sigmoid(post_mix * reciprocal_rms * post_scale + post_base)
        tl.store(
            post_ptr + token_idx * HC_MULT + hc_idx,
            post,
            mask=hc_mask,
        )

    hidden_offsets = hidden_block_idx * BLOCK_D + tl.arange(0, BLOCK_D)
    hidden_mask = hidden_offsets < HIDDEN_SIZE
    x_row = x_ptr + token_idx * K_TOTAL
    output = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for channel_idx in tl.static_range(HC_MULT):
        channel = tl.load(
            x_row + channel_idx * HIDDEN_SIZE + hidden_offsets,
            mask=hidden_mask,
            other=0.0,
        ).to(tl.float32)
        channel_gate = tl.sum(tl.where(hc_idx == channel_idx, pre, 0.0), axis=0)
        output += channel_gate * channel

    if norm_weight_ptr is not None:
        # The readout rounds to the activation dtype before RMSNorm.
        output = output.to(output_ptr.dtype.element_ty).to(tl.float32)
        variance = tl.sum(tl.where(hidden_mask, output * output, 0.0), 0) / HIDDEN_SIZE
        norm_weight = tl.load(
            norm_weight_ptr + hidden_offsets, mask=hidden_mask, other=0.0
        ).to(tl.float32)
        output = (output * tl.rsqrt(variance + OUTPUT_NORM_EPS)) * norm_weight

    tl.store(
        output_ptr + token_idx * HIDDEN_SIZE + hidden_offsets,
        output.to(output_ptr.dtype.element_ty),
        mask=hidden_mask,
    )


@triton.jit
def _ihc_post_kernel(
    x_ptr,
    residual_ptr,
    post_ptr,
    output_ptr,
    HIDDEN_SIZE: tl.constexpr,
    HC_MULT: tl.constexpr,
    HC_POW2: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    hidden_block_idx = tl.program_id(1)
    hc_idx = tl.arange(0, HC_POW2)
    hc_mask = hc_idx < HC_MULT
    post = tl.load(
        post_ptr + token_idx * HC_MULT + hc_idx,
        mask=hc_mask,
        other=0.0,
    )

    hidden_offsets = hidden_block_idx * BLOCK_D + tl.arange(0, BLOCK_D)
    hidden_mask = hidden_offsets < HIDDEN_SIZE
    x = tl.load(
        x_ptr + token_idx * HIDDEN_SIZE + hidden_offsets,
        mask=hidden_mask,
        other=0.0,
    ).to(tl.float32)
    residual_row = residual_ptr + token_idx * HC_MULT * HIDDEN_SIZE
    output_row = output_ptr + token_idx * HC_MULT * HIDDEN_SIZE
    for channel_idx in tl.static_range(HC_MULT):
        residual = tl.load(
            residual_row + channel_idx * HIDDEN_SIZE + hidden_offsets,
            mask=hidden_mask,
            other=0.0,
        ).to(tl.float32)
        channel_gate = tl.sum(tl.where(hc_idx == channel_idx, post, 0.0), axis=0)
        channel_gate = channel_gate.to(x_ptr.dtype.element_ty).to(tl.float32)
        product = (channel_gate * x).to(x_ptr.dtype.element_ty).to(tl.float32)
        output = product + residual
        tl.store(
            output_row + channel_idx * HIDDEN_SIZE + hidden_offsets,
            output.to(output_ptr.dtype.element_ty),
            mask=hidden_mask,
        )


@triton.jit
def _ihc_decode_stage1(
    x_ptr,
    fn_ptr,
    part_ptr,
    Sub,
    Mix,
    Updated,
    WIDTH: tl.constexpr,
    K_TOTAL: tl.constexpr,
    HC_MULT: tl.constexpr,
    HC_POW2: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PARTIAL_STRIDE: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1)
    m_idx = tl.arange(0, HC_POW2)
    m_mask = m_idx < HC_MULT

    k_offs = pid_s * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < K_TOTAL

    x_tile = tl.load(x_ptr + pid_t * K_TOTAL + k_offs, mask=k_mask, other=0.0).to(
        tl.float32
    )
    sub = tl.load(Sub + pid_t * WIDTH + k_offs % WIDTH, k_mask, other=0).to(tl.float32)
    mix = (
        tl.load(Mix + pid_t * HC_MULT + k_offs // WIDTH, k_mask, other=0)
        .to(x_ptr.dtype.element_ty)
        .to(tl.float32)
    )
    product = (sub * mix).to(x_ptr.dtype.element_ty).to(tl.float32)
    x_tile = (x_tile + product).to(x_ptr.dtype.element_ty).to(tl.float32)
    tl.store(Updated + pid_t * K_TOTAL + k_offs, x_tile, k_mask)
    sumsq = tl.sum(x_tile * x_tile, axis=0)

    fn_offs = m_idx[:, None] * K_TOTAL + k_offs[None, :]
    fn_mask = m_mask[:, None] & k_mask[None, :]
    mix_pre = tl.sum(
        tl.load(fn_ptr + fn_offs, mask=fn_mask, other=0.0) * x_tile[None, :], axis=1
    )
    mix_post = tl.sum(
        tl.load(fn_ptr + HC_MULT * K_TOTAL + fn_offs, mask=fn_mask, other=0.0)
        * x_tile[None, :],
        axis=1,
    )

    base = part_ptr + (pid_t * NUM_SPLITS + pid_s) * PARTIAL_STRIDE
    tl.store(base, sumsq)
    tl.store(base + 1 + m_idx, mix_pre, mask=m_mask)
    tl.store(base + 1 + HC_POW2 + m_idx, mix_post, mask=m_mask)


def ihc_pre(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    hc_eps: float,
    norm_eps: float,
    *,
    norm_weight: torch.Tensor | None = None,
    output_norm_eps: float = 0.0,
    bf16_decode: bool = False,
    post_input: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse Nex-N3 readout and optional RMSNorm, producing FP32 post gates."""
    assert x.dim() == 3
    assert x.is_cuda and weight.is_cuda and scale.is_cuda and base.is_cuda
    assert weight.dtype == torch.float32
    assert scale.dtype == torch.float32 and base.dtype == torch.float32

    x = x.contiguous()
    assert weight.is_contiguous()
    scale = scale.contiguous()
    base = base.contiguous()
    num_tokens, hc_mult, hidden_size = x.shape
    if norm_weight is not None:
        assert norm_weight.is_cuda and norm_weight.shape == (hidden_size,)
        norm_weight = norm_weight.contiguous()
    k_total = hc_mult * hidden_size
    assert weight.shape == (2 * hc_mult, k_total)
    assert scale.shape == (2,)
    assert base.shape == (2 * hc_mult,)

    if num_tokens == 0:
        return (
            torch.empty((0, hidden_size), dtype=x.dtype, device=x.device),
            torch.empty((0, hc_mult), dtype=torch.float32, device=x.device),
        )

    output = torch.empty((num_tokens, hidden_size), dtype=x.dtype, device=x.device)
    post = torch.empty((num_tokens, hc_mult), dtype=torch.float32, device=x.device)
    hc_pow2 = triton.next_power_of_2(hc_mult)
    block_k = _BLOCK_K
    if bf16_decode and num_tokens < 128:
        block_k = 256 if num_tokens <= 8 else 2048 if num_tokens <= 32 else 4096
    num_splits = triton.cdiv(k_total, block_k)
    partial_stride = 1 + 2 * hc_pow2
    partial = torch.empty(
        (num_tokens, num_splits, partial_stride),
        dtype=torch.float32,
        device=x.device,
    )

    stage1 = _ihc_pre_stage1
    grid = (num_tokens, num_splits)
    stage1_args = {"num_warps": 8}
    if post_input is not None:
        sub, mix, updated = post_input
        stage1 = _ihc_decode_stage1
        stage1_args.update(Sub=sub, Mix=mix, Updated=updated, WIDTH=hidden_size)
    elif (
        current_platform.is_device_capability(90)
        and x.dtype == torch.bfloat16
        and num_tokens >= 128
    ):
        block_m = 128 if num_tokens >= 4096 else 64
        stage1 = _ihc_pre_stage1_tiled
        grid = (triton.cdiv(num_tokens, block_m), num_splits)
        stage1_args = dict(
            NUM_TOKENS=num_tokens,
            BLOCK_M=block_m,
            BLOCK_N=max(16, 2 * hc_pow2),
            INNER_K=64,
            num_warps=8 if block_m == 128 else 4,
            num_stages=4,
        )
    stage1[grid](
        x,
        weight,
        partial,
        K_TOTAL=k_total,
        HC_MULT=hc_mult,
        HC_POW2=hc_pow2,
        NUM_SPLITS=num_splits,
        BLOCK_K=block_k,
        PARTIAL_STRIDE=partial_stride,
        enable_fp_fusion=False,
        **stage1_args,
    )
    block_d = (
        triton.next_power_of_2(hidden_size) if norm_weight is not None else _BLOCK_D
    )
    _ihc_pre_stage2[(num_tokens, triton.cdiv(hidden_size, block_d))](
        post_input[2] if post_input is not None else x,
        partial,
        scale,
        base,
        output,
        post,
        norm_weight,
        HIDDEN_SIZE=hidden_size,
        K_TOTAL=k_total,
        HC_MULT=hc_mult,
        HC_POW2=hc_pow2,
        NUM_SPLITS=num_splits,
        PARTIAL_STRIDE=partial_stride,
        BLOCK_D=block_d,
        NORM_EPS=norm_eps,
        HC_EPS=hc_eps,
        OUTPUT_NORM_EPS=output_norm_eps,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output, post


def ihc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
) -> torch.Tensor:
    """Scatter a sub-block output back over the iHC residual channels."""
    assert x.dim() == 2
    assert x.is_cuda and residual.is_cuda and post.is_cuda
    assert post.dtype == torch.float32

    x = x.contiguous()
    residual = residual.contiguous()
    post = post.contiguous()
    num_tokens, hidden_size = x.shape
    hc_mult = post.shape[-1]
    assert residual.shape == (num_tokens, hc_mult, hidden_size)
    assert post.shape == (num_tokens, hc_mult)

    if num_tokens == 0:
        return torch.empty((0, hc_mult, hidden_size), dtype=x.dtype, device=x.device)

    output = torch.empty(
        (num_tokens, hc_mult, hidden_size), dtype=x.dtype, device=x.device
    )
    _ihc_post_kernel[(num_tokens, triton.cdiv(hidden_size, _BLOCK_D))](
        x,
        residual,
        post,
        output,
        HIDDEN_SIZE=hidden_size,
        HC_MULT=hc_mult,
        HC_POW2=triton.next_power_of_2(hc_mult),
        BLOCK_D=_BLOCK_D,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


def ihc_post_pre(sub, residual, post, weight, scale, bias, rms_eps, hc_eps, *, norm):
    """Apply BF16 residual writeback in the decode gate projection."""
    updated = torch.empty_like(residual, memory_format=torch.contiguous_format)
    hidden, post = ihc_pre(
        residual,
        weight,
        scale,
        bias,
        hc_eps,
        rms_eps,
        norm_weight=norm.weight,
        output_norm_eps=norm.variance_epsilon,
        bf16_decode=True,
        post_input=(sub.contiguous(), post.contiguous(), updated),
    )
    return updated, hidden, post.unsqueeze(-1)


def identity_pre(
    residual,
    weight,
    scale,
    bias,
    rms_eps,
    hc_eps,
    *,
    norm=None,
    bf16_decode=False,
):
    if triton_ihc_supported(residual):
        hidden, post = ihc_pre(
            residual,
            weight,
            scale,
            bias,
            hc_eps,
            rms_eps,
            norm_weight=norm.weight if norm is not None else None,
            output_norm_eps=norm.variance_epsilon if norm is not None else 0.0,
            bf16_decode=bf16_decode,
        )
        return hidden, post.unsqueeze(-1)
    streams = residual.shape[-2]
    flat = residual.flatten(-2).float()
    gates = F.linear(flat, weight)
    gates = gates * torch.rsqrt(flat.square().mean(-1, keepdim=True) + rms_eps)
    pre = torch.sigmoid(gates[..., :streams] * scale[0] + bias[:streams]) + hc_eps
    post = 2 * torch.sigmoid(gates[..., streams:] * scale[1] + bias[streams:])
    hidden = (pre.unsqueeze(-1) * residual.float()).sum(-2).to(residual.dtype)
    if norm is not None:
        hidden = norm(hidden)
    return hidden, post.unsqueeze(-1)


def identity_post(hidden, residual, post):
    if triton_ihc_supported(hidden):
        return ihc_post(hidden, residual, post.squeeze(-1))
    return residual + post.to(residual.dtype) * hidden.unsqueeze(-2)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernels for the Muse Glimmer text decoder."""

from functools import cache

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton


@triton.jit
def _apply_gate_kernel(
    X,
    Gate,
    Out,
    stride,
    width: tl.constexpr,
    BLOCK: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < width
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    gate = tl.load(Gate + row * stride + col, mask, other=0)
    idx = row * width + col
    value = tl.load(X + idx, mask, other=0)
    # Match the rounding of torch.sigmoid on the packed gate.
    weight = tl.sigmoid(gate.to(tl.float32)).to(tl.bfloat16)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(Out + idx, value * weight, mask)


def apply_packed_gate(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Read the strided gate directly from the packed QKVG projection."""
    if (
        not x.is_contiguous()
        or gate.stride(-1) != 1
        or x.dtype != torch.bfloat16
        or gate.dtype != x.dtype
    ):
        return torch.sigmoid(gate) * x
    n, width = x.shape
    out = torch.empty_like(x)
    if n:
        block = 1024
        _apply_gate_kernel[(n, triton.cdiv(width, block))](
            x,
            gate,
            out,
            gate.stride(0),
            width,
            block,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )
    return out


@triton.jit(do_not_specialize=["num_tokens"])
def _weightless_qk_norm_rope_kernel(
    qkv,
    positions,
    cos_sin_cache,
    q,
    k,
    num_tokens,
    qkv_stride,
    position_stride,
    num_q_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    eps: tl.constexpr,
    q_scale: tl.constexpr,
    BLOCK: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    # Each program handles the same head across a block of tokens.
    tokens = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    head = tl.program_id(1)
    cols = tl.arange(0, 64)
    active = tokens < num_tokens
    rows = tokens.to(tl.int64)
    src = qkv + rows[:, None] * qkv_stride + head * 128 + cols[None, :]
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    x = tl.load(src, active[:, None], 0.0).to(tl.float32)
    y = tl.load(src + 64, active[:, None], 0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x + y * y, axis=1) / 128 + eps)
    # Keep both BF16 rounding points in the unfused norm and query scale.
    x = (x * inv[:, None]).to(tl.bfloat16).to(tl.float32)
    y = (y * inv[:, None]).to(tl.bfloat16).to(tl.float32)
    if head < num_q_heads:
        x = (x * q_scale).to(tl.bfloat16).to(tl.float32)
        y = (y * q_scale).to(tl.bfloat16).to(tl.float32)
        dst = q + (rows * num_q_heads + head)[:, None] * 128 + cols[None, :]
    else:
        row = rows * num_kv_heads + head - num_q_heads
        dst = k + row[:, None] * 128 + cols[None, :]

    if cos_sin_cache is not None:
        pos = tl.load(positions + rows * position_stride, active, 0).to(tl.int64)
        angles = cos_sin_cache + pos[:, None] * 128 + cols[None, :]
        cos = tl.load(angles).to(tl.float32)
        sin = tl.load(angles + 64).to(tl.float32)
        x, y = x * cos - y * sin, y * cos + x * sin

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(dst, x, active[:, None])
    tl.store(dst + 64, y, active[:, None])


def fused_weightless_qk_norm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
    q_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize packed BF16 Q/K with 128-wide heads, scale Q and apply NeoX RoPE."""
    n = qkv.shape[0]
    q = qkv.new_empty((n, num_q_heads * 128))
    k = qkv.new_empty((n, num_kv_heads * 128))
    if n == 0:
        return q, k
    block = 8
    grid = (triton.cdiv(n, block), num_q_heads + num_kv_heads)
    _weightless_qk_norm_rope_kernel[grid](
        qkv,
        positions,
        cos_sin_cache,
        q,
        k,
        n,
        qkv.stride(0),
        positions.stride(0),
        num_q_heads,
        num_kv_heads,
        eps,
        q_scale,
        block,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return q, k


@cache
def _bf16_soft_cap_table(
    device: torch.device, scale: float, cap: float
) -> torch.Tensor:
    # The 128 KiB table preserves all four BF16 rounding steps, including tanh.
    bits = torch.arange(1 << 16, device=device, dtype=torch.int32)
    values = bits.to(torch.int16).view(torch.bfloat16)
    return cap * torch.tanh((values * scale) / cap)


@triton.jit(do_not_specialize=["n"])
def _soft_cap_kernel(x, table, out, n, BLOCK: tl.constexpr, launch_pdl: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    values = tl.load(x + offsets, offsets < n, other=0)
    index = values.to(tl.uint16, bitcast=True).to(tl.int32)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(out + offsets, tl.load(table + index), offsets < n)


def scale_and_soft_cap(
    logits: torch.Tensor, scale: float, cap: float | None
) -> torch.Tensor:
    """Apply the model's output scale before soft-capping the logits."""
    if cap is None:
        return logits * scale
    if (
        HAS_TRITON
        and logits.is_cuda
        and logits.dtype == torch.bfloat16
        and logits.is_contiguous()
        and logits.numel() > 0
    ):
        table = _bf16_soft_cap_table(logits.device, scale, cap)
        out = torch.empty_like(logits)
        block = 2048
        _soft_cap_kernel[(triton.cdiv(logits.numel(), block),)](
            logits,
            table,
            out,
            logits.numel(),
            block,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )
        return out
    return cap * torch.tanh((logits * scale) / cap)


@triton.jit
def _sandwich_norm_kernel(
    X,
    Residual,
    Post,
    Pre,
    Y,
    ResidualOut,
    x_stride,
    residual_stride,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    POST_EPS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    col = tl.arange(0, BLOCK)
    mask = col < WIDTH
    row = tl.program_id(0).to(tl.int64)
    idx = row * WIDTH + col
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    x = tl.load(X + row * x_stride + col, mask, other=0.0).to(tl.float32)
    r = tl.load(Residual + row * residual_stride + col, mask, other=0.0).to(tl.float32)
    post = tl.load(Post + col, mask, other=0.0).to(tl.float32) + 1.0
    pre = tl.load(Pre + col, mask, other=0.0).to(tl.float32) + 1.0
    scale = tl.rsqrt(tl.sum(x * x, 0) / WIDTH + POST_EPS)
    # Keep the sum in FP32 for the next norm. Both stores round to BF16.
    value = x * scale * post + r
    tl.store(ResidualOut + idx, value, mask)
    scale = tl.rsqrt(tl.sum(value * value, 0) / WIDTH + PRE_EPS)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(Y + idx, value * scale * pre, mask)


def fused_sandwich_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    post_eps: float,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = x.shape
    assert 0 < width <= 8192 and x.shape == residual.shape
    assert x.stride(-1) == residual.stride(-1) == 1
    assert post_weight.shape == pre_weight.shape == (width,)
    assert post_weight.stride(0) == pre_weight.stride(0) == 1
    y = x.new_empty((rows, width))
    out = torch.empty_like(y)
    if rows:
        _sandwich_norm_kernel[(rows,)](
            x,
            residual,
            post_weight,
            pre_weight,
            y,
            out,
            x.stride(0),
            residual.stride(0),
            width,
            triton.next_power_of_2(width),
            post_eps,
            pre_eps,
            num_warps=4,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )
    return y, out

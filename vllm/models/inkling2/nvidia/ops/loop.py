# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Loop message controllers, batched over streams.

A controller blends a fp32 message into a fp32 sublayer input `dest`: from
`h = down(rms([dest, message]))` (bf16), `out = (1 - tanh(forget(h))) * dest +
tanh(gain(h)) * message` in fp32, unfused as the reference. The output feeds
the sublayer's RMSNorm, applied in the same kernel.
"""

import torch

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.triton_utils import tl, tldevice, triton

from .norm import rsqrt


@triton.jit
def _project_blend_kernel(
    Hidden,
    Up,
    Dest,
    Message,
    Blend,
    tokens,
    stride_dest_s,
    D: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    stream = tl.program_id(2).to(tl.int64)
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    gain_acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    forget_acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k0 in range(0, RANK, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        k_mask = ks < RANK
        hidden = tl.load(
            Hidden + (stream * tokens + rows[:, None]) * RANK + ks[None, :],
            (rows[:, None] < tokens) & k_mask[None, :],
            other=0.0,
        )
        up = Up + (stream * 2 * D + cols[:, None]) * RANK + ks[None, :]
        gain_w = tl.load(up, (cols[:, None] < D) & k_mask[None, :], other=0.0)
        forget_w = tl.load(
            up + D * RANK, (cols[:, None] < D) & k_mask[None, :], other=0.0
        )
        gain_acc = tl.dot(hidden, tl.trans(gain_w), gain_acc)
        forget_acc = tl.dot(hidden, tl.trans(forget_w), forget_acc)
    gain = tldevice.tanh(gain_acc)
    forget = tldevice.tanh(forget_acc)
    mask = (rows[:, None] < tokens) & (cols[None, :] < D)
    offset = rows[:, None] * D + cols[None, :]
    dest = tl.load(Dest + stream * stride_dest_s + offset, mask, other=0.0)
    message = tl.load(Message + stream * tokens * D + offset, mask, other=0.0)
    tl.store(
        Blend + stream * tokens * D + offset,
        (1.0 - forget) * dest + gain * message,
        mask,
    )
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _stream_rms_norm_kernel(
    X,
    NormW,
    Out,
    stride_w_s,
    T,
    norm_eps,
    D: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    # Match _blend_rms_norm_kernel's head-tail reduction order.
    HEAD: tl.constexpr = triton.next_power_of_2(D + 1) // 2
    s = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    row = s * T + t
    X += row * D
    NormW += s * stride_w_s
    Out += row * D
    head = tl.arange(0, HEAD)
    x = tl.load(X + head)
    sum_sq = tl.sum(x * x)
    if D > HEAD:
        tail = HEAD + tl.arange(0, triton.next_power_of_2(D - HEAD))
        mask = tail < D
        x_tail = tl.load(X + tail, mask, other=0.0)
        sum_sq += tl.sum(x_tail * x_tail)
    rstd = rsqrt(tl.div_rn(sum_sq, D) + norm_eps)
    y = x * rstd * tl.load(NormW + head).to(tl.float32)
    tl.store(Out + head, y.to(Out.dtype.element_ty))
    if D > HEAD:
        w = tl.load(NormW + tail, mask, other=0).to(tl.float32)
        tl.store(Out + tail, (x_tail * rstd * w).to(Out.dtype.element_ty), mask)


def project_blend_rms_norm(
    dest: torch.Tensor,
    message: torch.Tensor,
    hidden: torch.Tensor,
    up: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> torch.Tensor:
    """Apply the controller up projection and gates before storing the FP32 blend."""
    streams, tokens, dim = message.shape
    rank = hidden.shape[-1]
    assert hidden.shape == (streams, tokens, rank) and hidden.is_contiguous()
    assert up.shape == (streams, 2 * dim, rank) and up.is_contiguous()
    assert message.is_contiguous() and dest.shape == message.shape
    assert dest.stride(1) == dim and dest.stride(2) == 1
    assert dest.dtype == message.dtype == torch.float32
    assert norm_weight.shape == (streams, dim) and norm_weight.stride(1) == 1
    out = message.new_empty((streams, tokens, dim), dtype=torch.bfloat16)
    if tokens:
        blend = torch.empty_like(message)
        block_m = 16
        # Use narrower N tiles when the wider grid under-fills SM12x.
        block_n = (
            32
            if streams * triton.cdiv(tokens, block_m) * triton.cdiv(dim, 64) < 512
            else 64
        )
        block_k = min(64, max(16, triton.next_power_of_2(rank)))
        launch_pdl = current_platform.is_arch_support_pdl()
        _project_blend_kernel[
            (triton.cdiv(tokens, block_m), triton.cdiv(dim, block_n), streams)
        ](
            hidden,
            up,
            dest,
            message,
            blend,
            tokens,
            dest.stride(0),
            D=dim,
            RANK=rank,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            launch_pdl=launch_pdl,
            num_warps=4,
            num_stages=3,
        )
        _stream_rms_norm_kernel[(streams, tokens)](
            blend,
            norm_weight,
            out,
            norm_weight.stride(0),
            tokens,
            norm_eps,
            D=dim,
            launch_pdl=launch_pdl,
            num_warps=8,
        )
    return out


@triton.jit
def _pair_rms_norm_kernel(
    Dest,
    Message,
    Out,
    stride_dest_s,
    T,
    eps,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    dest = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0)
    message = tl.load(Message + (s * T + t) * D + cols, mask, other=0)
    dest_rstd = rsqrt(tl.div_rn(tl.sum(dest * dest), D) + eps)
    message_rstd = rsqrt(tl.div_rn(tl.sum(message * message), D) + eps)
    out = Out + (s * T + t) * (2 * D)
    tl.store(out + cols, (dest * dest_rstd).to(Out.dtype.element_ty), mask)
    tl.store(out + D + cols, (message * message_rstd).to(Out.dtype.element_ty), mask)


def pair_rms_norm(dest: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """bf16 `(S, T, 2D)` `[rms(dest), rms(message)]` of fp32 `(S, T, D)`
    inputs, weightless; `dest` may broadcast over streams (stride 0)."""
    num_streams, num_tokens, d = message.shape
    assert dest.shape == message.shape and message.is_contiguous()
    assert dest.stride(1) == d and dest.stride(2) == 1
    assert dest.dtype == message.dtype == torch.float32
    out = message.new_empty((num_streams, num_tokens, 2 * d), dtype=torch.bfloat16)
    if num_tokens:
        _pair_rms_norm_kernel[(num_streams, num_tokens)](
            dest,
            message,
            out,
            dest.stride(0),
            num_tokens,
            1e-6,
            D=d,
            BLOCK=triton.next_power_of_2(d),
            num_warps=8,
        )
    return out


@triton.jit
def _blend(Dest, Message, GainForget, cols, D: tl.constexpr):
    mask = cols < D
    gain = tldevice.tanh(tl.load(GainForget + cols, mask, other=0))
    forget = tldevice.tanh(tl.load(GainForget + D + cols, mask, other=0))
    dest = tl.load(Dest + cols, mask, other=0)
    return (1.0 - forget) * dest + gain * tl.load(Message + cols, mask, other=0)


@triton.jit
def _blend_rms_norm_kernel(
    Dest,
    Message,
    GainForget,
    NormW,
    Out,
    stride_dest_s,
    stride_w_s,
    T,
    norm_eps,
    D: tl.constexpr,
):
    # A power-of-two head and a masked tail instead of one padded block: D is
    # 9 * 2^k, so the tail is exact and its mask folds away.
    HEAD: tl.constexpr = triton.next_power_of_2(D + 1) // 2
    s = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    row = s * T + t
    Dest += s * stride_dest_s + t * D
    Message += row * D
    GainForget += row * (2 * D)
    NormW += s * stride_w_s
    Out += row * D
    head = tl.arange(0, HEAD)
    x = _blend(Dest, Message, GainForget, head, D)
    sum_sq = tl.sum(x * x)
    if D > HEAD:
        tail = HEAD + tl.arange(0, triton.next_power_of_2(D - HEAD))
        x_tail = _blend(Dest, Message, GainForget, tail, D)
        sum_sq += tl.sum(x_tail * x_tail)
    rstd = rsqrt(tl.div_rn(sum_sq, D) + norm_eps)
    y = x * rstd * tl.load(NormW + head).to(tl.float32)
    tl.store(Out + head, y.to(Out.dtype.element_ty))
    if D > HEAD:
        mask = tail < D
        w = tl.load(NormW + tail, mask, other=0).to(tl.float32)
        tl.store(Out + tail, (x_tail * rstd * w).to(Out.dtype.element_ty), mask)


def blend_rms_norm(
    dest: torch.Tensor,
    message: torch.Tensor,
    gain_forget: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> torch.Tensor:
    """bf16 `(S, T, D)` RMSNorm (row `s` of `norm_weight` `(S, D)`) of
    `(1 - tanh(forget)) * dest + tanh(gain) * message`, with fp32 `(S, T, D)`
    `dest` (may broadcast over streams) and `message`, and fp32 `(S, T, 2D)`
    `gain_forget` = `[gain, forget]`. `norm_weight` may broadcast too."""
    num_streams, num_tokens, d = message.shape
    assert dest.shape == message.shape and message.is_contiguous()
    assert dest.stride(1) == d and dest.stride(2) == 1
    assert gain_forget.shape == (num_streams, num_tokens, 2 * d)
    assert gain_forget.is_contiguous() and gain_forget.dtype == torch.float32
    assert norm_weight.shape == (num_streams, d) and norm_weight.stride(1) == 1
    out = message.new_empty((num_streams, num_tokens, d), dtype=torch.bfloat16)
    if num_tokens:
        _blend_rms_norm_kernel[(num_streams, num_tokens)](
            dest,
            message,
            gain_forget,
            norm_weight,
            out,
            dest.stride(0),
            norm_weight.stride(0),
            num_tokens,
            norm_eps,
            D=d,
            # Few rows are latency-bound and gain from more warps per row. The
            # warp count sets the reduction order, so it stays fixed in
            # batch-invariant mode.
            num_warps=(
                16
                if num_streams * num_tokens <= 256 and not envs.VLLM_BATCH_INVARIANT
                else 8
            ),
            # The blend is unfused (no FMA), as the reference.
            enable_fp_fusion=False,
        )
    return out

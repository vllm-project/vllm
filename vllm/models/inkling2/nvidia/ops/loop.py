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
from vllm.triton_utils import tl, tldevice, triton

from .norm import rsqrt


# `T` (the batch's tokens) only locates rows.
@triton.jit(do_not_specialize=["T"])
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


@triton.jit(do_not_specialize=["T"])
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

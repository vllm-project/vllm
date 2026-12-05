# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Loop message controllers, batched over streams.

A controller blends a fp32 message into a fp32 sublayer input `dest`: from
`h = down(rms([dest, message]))` (bf16), `out = (1 - tanh(forget(h))) * dest +
tanh(gain(h)) * message` in fp32, unfused as the reference. The output feeds
the sublayer's RMSNorm, applied in the same kernel.
"""

import torch

from vllm.triton_utils import tl, triton

from .norm import rsqrt


@triton.jit
def _tanh_approx(x):
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;",
        "=f,f",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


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
    HEAD: tl.constexpr,
    TAIL: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    TAIL_EXACT: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    row = s * T + t
    dest_base = Dest + s * stride_dest_s + t * D
    msg_base = Message + row * D
    gf_base = GainForget + row * (2 * D)
    w_base = NormW + s * stride_w_s
    out_base = Out + row * D

    # Power-of-two head (2048 for D=2304, 4096 for D=4608).
    # forget*dest before loading gain/message to minimize register pressure.
    ch = tl.arange(0, HEAD)
    forget_h = _tanh_approx(tl.load(gf_base + D + ch))
    dest_h = tl.load(dest_base + ch)
    x_h = (1.0 - forget_h) * dest_h
    gain_h = _tanh_approx(tl.load(gf_base + ch))
    msg_h = tl.load(msg_base + ch)
    x_h = x_h + gain_h * msg_h
    sum_sq = tl.sum(x_h * x_h)

    if HAS_TAIL:
        ct = tl.arange(0, TAIL_BLOCK)
        if TAIL_EXACT:
            forget_t = _tanh_approx(tl.load(gf_base + D + HEAD + ct))
            dest_t = tl.load(dest_base + HEAD + ct)
            x_t = (1.0 - forget_t) * dest_t
            gain_t = _tanh_approx(tl.load(gf_base + HEAD + ct))
            msg_t = tl.load(msg_base + HEAD + ct)
            x_t = x_t + gain_t * msg_t
            sum_sq = sum_sq + tl.sum(x_t * x_t)
        else:
            mt = ct < TAIL
            forget_t = _tanh_approx(tl.load(gf_base + D + HEAD + ct, mt, other=0.0))
            dest_t = tl.load(dest_base + HEAD + ct, mt, other=0.0)
            x_t = (1.0 - forget_t) * dest_t
            gain_t = _tanh_approx(tl.load(gf_base + HEAD + ct, mt, other=0.0))
            msg_t = tl.load(msg_base + HEAD + ct, mt, other=0.0)
            x_t = x_t + gain_t * msg_t
            sum_sq = sum_sq + tl.sum(x_t * x_t)

    rstd = rsqrt(tl.div_rn(sum_sq, D) + norm_eps)
    y_h = (x_h * rstd) * tl.load(w_base + ch).to(tl.float32)
    tl.store(out_base + ch, y_h.to(Out.dtype.element_ty))

    if HAS_TAIL:
        ct = tl.arange(0, TAIL_BLOCK)
        if TAIL_EXACT:
            y_t = (x_t * rstd) * tl.load(w_base + HEAD + ct).to(tl.float32)
            tl.store(out_base + HEAD + ct, y_t.to(Out.dtype.element_ty))
        else:
            mt = ct < TAIL
            y_t = (x_t * rstd) * tl.load(w_base + HEAD + ct, mt, other=0.0).to(
                tl.float32
            )
            tl.store(out_base + HEAD + ct, y_t.to(Out.dtype.element_ty), mt)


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
        head = 1 << (d.bit_length() - 1)
        tail = d - head
        has_tail = tail > 0
        tail_block = triton.next_power_of_2(tail) if has_tail else 1
        tail_exact = has_tail and (tail == tail_block)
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
            HEAD=head,
            TAIL=tail,
            TAIL_BLOCK=tail_block,
            HAS_TAIL=has_tail,
            TAIL_EXACT=tail_exact,
            num_warps=8,
            # The blend is unfused (no FMA), as the reference.
            enable_fp_fusion=False,
        )
    return out

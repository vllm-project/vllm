# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Loop message controllers, batched over streams.

A controller blends a fp32 message into a fp32 sublayer input `dest`: from
`h = down(rms([dest, message]))` (bf16), `out = (1 - tanh(forget(h))) * dest +
tanh(gain(h)) * message` in fp32, unfused as the reference. The output feeds
the sublayer's RMSNorm, applied in the same kernel.
"""

from typing import NamedTuple

import torch

from vllm import envs
from vllm.platforms import current_platform
from vllm.triton_utils import tl, tldevice, triton

from .ll_gemm_sm120 import sm12x_bf16_ll_gemm
from .norm import rsqrt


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


# Small batches: the down projection on `sm12x_bf16_ll_gemm` (a split-K
# whose last program sums the K splits in order; cuBLAS runs one CTA per stream
# at low M, and its split-K reduces in bf16 for some shapes), the up projection
# fused into the blend, then the RMSNorm. No block size that orders a sum
# depends on the number of tokens: the GEMM's K split follows the weight shape
# only and the blend's column chunks are the RMSNorm's partial sums, so a row
# alone equals the same row in any batch.
FUSED_MAX_TOKENS = 256
_BT = 16
_BLOCK_C = 64


class _Launch(NamedTuple):
    """Grid and block sizes of the blend. Only `blocks` (row blocks of `_BT`)
    depends on the number of tokens."""

    blocks: int
    block_c: int
    chunks: int


def _launch(num_tokens: int, d: int) -> _Launch:
    return _Launch(
        blocks=triton.cdiv(num_tokens, _BT),
        block_c=_BLOCK_C,
        chunks=triton.cdiv(d, _BLOCK_C),
    )


@triton.jit
def _controller_blend_kernel(
    Hidden,
    GainForget,
    Dest,
    Message,
    X,
    SumSq,
    T,
    stride_gf_s,
    stride_dest_s,
    D: tl.constexpr,
    R: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    """Program `(s, b, c)`: column chunk `c` of the fp32 blend
    `(1 - tanh(forget)) * dest + tanh(gain) * message` (unfused, as the
    reference) for row block `b`, and the chunk's row sums of squares."""
    s = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1)
    c = tl.program_id(2)
    rows = b * BT + tl.arange(0, BT)
    rmask = rows < T
    r = tl.arange(0, R)
    h_ptrs = Hidden + (s * T + rows[:, None]) * R + r[None, :]
    h = tl.load(h_ptrs, rmask[:, None], other=0)
    cols = c * BC + tl.arange(0, BC)
    cmask = cols < D
    gf = GainForget + s * stride_gf_s + cols[:, None] * R + r[None, :]
    wg = tl.load(gf, cmask[:, None], other=0)
    wf = tl.load(gf + D * R, cmask[:, None], other=0)
    gain = tldevice.tanh(tl.dot(h, tl.trans(wg)))
    forget = tldevice.tanh(tl.dot(h, tl.trans(wf)))
    m = rmask[:, None] & cmask[None, :]
    dest = tl.load(
        Dest + s * stride_dest_s + rows[:, None].to(tl.int64) * D + cols[None, :],
        m,
        other=0,
    )
    msg = tl.load(Message + (s * T + rows[:, None]) * D + cols[None, :], m, other=0)
    x = (1.0 - forget) * dest + gain * msg
    tl.store(X + (s * T + rows[:, None]) * D + cols[None, :], x, m)
    tl.store(
        SumSq + (s * tl.num_programs(2) + c) * T + rows, tl.sum(x * x, axis=1), rmask
    )


@triton.jit
def _controller_norm_kernel(
    X,
    SumSq,
    NormW,
    Out,
    T,
    stride_w_s,
    norm_eps,
    D: tl.constexpr,
    CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Row `(s, t)`: the RMSNorm of the blend, its chunk sums of squares
    added in order."""
    s = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    ss = tl.load(SumSq + s * CHUNKS * T + t)
    for i in tl.static_range(1, CHUNKS):
        ss += tl.load(SumSq + (s * CHUNKS + i) * T + t)
    rstd = rsqrt(tl.div_rn(ss, D) + norm_eps)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    x = tl.load(X + (s * T + t) * D + cols, mask, other=0)
    w = tl.load(NormW + s * stride_w_s + cols, mask, other=0).to(tl.float32)
    y = x * rstd * w
    tl.store(Out + (s * T + t) * D + cols, y.to(Out.dtype.element_ty), mask)


def use_fused_controller(message: torch.Tensor, down: torch.Tensor) -> bool:
    """Small batches on SM8x and SM90, for power-of-two gate ranks of at least
    16 (the blend's `tl.dot` over the rank). Off in batch-invariant mode:
    batches over `FUSED_MAX_TOKENS` tokens take the unfused path, which
    rounds differently, so a row would change with the batch. SM10x gains
    little over cuBLAS and SM12x runs the controllers on `sm12x_bf16_ll_gemm`
    and the unfused blend."""
    rank = down.shape[-2]
    return (
        0 < message.shape[1] <= FUSED_MAX_TOKENS
        and rank >= 16
        and rank & (rank - 1) == 0
        and not envs.VLLM_BATCH_INVARIANT
        and (
            current_platform.is_device_capability_family(80)
            or current_platform.is_device_capability(90)
        )
    )


def fused_controller(
    dest: torch.Tensor,
    message: torch.Tensor,
    down: torch.Tensor,
    gain_forget: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> torch.Tensor:
    """The stream-batched controllers and their RMSNorm: fp32 `(S, T, D)`
    `dest` (may broadcast over streams) and `message`, bf16 `down`
    `(S, R, 2D)` and `gain_forget` `(S, 2D, R)`, `norm_weight` `(S, D)` (may
    broadcast) -> bf16 `(S, T, D)`."""
    num_streams, num_tokens, d = message.shape
    rank = down.shape[1]
    assert dest.shape == message.shape and message.is_contiguous()
    assert dest.stride(1) == d and dest.stride(2) == 1
    assert dest.dtype == message.dtype == torch.float32
    assert down.shape == (num_streams, rank, 2 * d)
    assert gain_forget.shape == (num_streams, 2 * d, rank)
    assert gain_forget.stride(1) == rank and gain_forget.stride(2) == 1
    assert norm_weight.shape == (num_streams, d) and norm_weight.stride(1) == 1
    blocks, block_c, chunks = _launch(num_tokens, d)
    hidden = sm12x_bf16_ll_gemm(pair_rms_norm(dest, message), down)
    x = torch.empty_like(message)
    sumsq = torch.empty(
        (num_streams, chunks, num_tokens), dtype=torch.float32, device=message.device
    )
    _controller_blend_kernel[(num_streams, blocks, chunks)](
        hidden,
        gain_forget,
        dest,
        message,
        x,
        sumsq,
        num_tokens,
        gain_forget.stride(0),
        dest.stride(0),
        D=d,
        R=rank,
        BT=_BT,
        BC=block_c,
        num_warps=8,
        enable_fp_fusion=False,
    )
    out = message.new_empty((num_streams, num_tokens, d), dtype=torch.bfloat16)
    _controller_norm_kernel[(num_streams, num_tokens)](
        x,
        sumsq,
        norm_weight,
        out,
        num_tokens,
        norm_weight.stride(0),
        norm_eps,
        D=d,
        CHUNKS=chunks,
        BLOCK=triton.next_power_of_2(d),
        num_warps=8,
    )
    return out

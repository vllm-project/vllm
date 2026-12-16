# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Loop message controllers, batched over streams.

A controller blends a fp32 message into a fp32 sublayer input `dest`: from
`h = down(rms([dest, message]))` (bf16), `out = (1 - tanh(forget(h))) * dest +
tanh(gain(h)) * message` in fp32, unfused as the reference. The output feeds
the sublayer's RMSNorm.
"""

import torch

from vllm.platforms.rocm import on_gfx950
from vllm.triton_utils import tl, tldevice, triton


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
    dest_rstd = tl.rsqrt(tl.div_rn(tl.sum(dest * dest), D) + eps)
    message_rstd = tl.rsqrt(tl.div_rn(tl.sum(message * message), D) + eps)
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
def _project_blend_kernel(
    Dest,
    Message,
    H,
    W,
    Out,
    T,
    stride_ds,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
):
    s = tl.program_id(2)
    toks = tl.program_id(1) * M + tl.arange(0, M)
    d = tl.program_id(0) * N + tl.arange(0, N)
    k = tl.arange(0, K)
    gptr = W + ((s * 2 * D + d[:, None]) * K + k[None, :])
    hw = (s * T + toks[:, None]) * K + k[None, :]
    g = tl.load(gptr)
    f = tl.load(gptr + D * K)
    h = tl.load(H + hw, toks[:, None] < T, 0.0)
    gain = tl.dot(h, tl.trans(g))
    forget = tl.dot(h, tl.trans(f))
    indices = (s * T + toks[:, None]) * D + d[None, :]
    dest = tl.load(
        Dest + s * stride_ds + toks[:, None] * D + d[None, :], toks[:, None] < T, 0.0
    )
    msg = tl.load(Message + indices, toks[:, None] < T, 0.0)
    x = (1.0 - tldevice.tanh(forget)) * dest + tldevice.tanh(gain) * msg
    tl.store(Out + indices, x, toks[:, None] < T)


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
    BLOCK: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    row = s * T + t
    if GainForget is None:
        x = tl.load(Dest + row * D + cols, mask, other=0)
    else:
        dest = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0)
        message = tl.load(Message + row * D + cols, mask, other=0)
        gain = tldevice.tanh(tl.load(GainForget + row * (2 * D) + cols, mask, other=0))
        forget = tldevice.tanh(
            tl.load(GainForget + row * (2 * D) + D + cols, mask, other=0)
        )
        x = (1.0 - forget) * dest + gain * message
    rstd = tl.rsqrt(tl.div_rn(tl.sum(x * x), D) + norm_eps)
    y = x * rstd
    y = y * tl.load(NormW + s * stride_w_s + cols, mask, other=0).to(tl.float32)
    tl.store(Out + row * D + cols, y.to(Out.dtype.element_ty), mask)


def blend_rms_norm(
    dest: torch.Tensor,
    message: torch.Tensor,
    hidden: torch.Tensor,
    up: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> torch.Tensor:
    """bf16 `(S, T, D)` RMSNorm (row `s` of `norm_weight` `(S, D)`) of
    `(1 - tanh(forget)) * dest + tanh(gain) * message`, with fp32 `(S, T, D)`
    `dest` (may broadcast over streams) and `message`, and the gain and forget
    projections of the controller hidden states. `norm_weight` may broadcast too."""
    num_streams, num_tokens, d = message.shape
    assert dest.shape == message.shape and message.is_contiguous()
    assert dest.stride(1) == d and dest.stride(2) == 1
    assert hidden.shape[:2] == (num_streams, num_tokens)
    assert up.shape == (num_streams, 2 * d, hidden.shape[-1])
    assert norm_weight.shape == (num_streams, d) and norm_weight.stride(1) == 1
    # Keep gain and forget in registers for small batches. At larger
    # sizes hipBLASLt can change the K reduction order (e.g. 1816 rows
    # across three streams), so retain the original bmm there.
    if (
        d == 2304
        and 0 < num_tokens <= 512
        and hidden.shape[-1] == 64
        and hidden.dtype == up.dtype == torch.bfloat16
        and hidden.is_contiguous()
        and up.is_contiguous()
        and on_gfx950()
    ):
        m, n = 16, 32
        blended = torch.empty_like(message)
        _project_blend_kernel[(d // n, triton.cdiv(num_tokens, m), num_streams)](
            dest,
            message,
            hidden,
            up,
            blended,
            num_tokens,
            dest.stride(0),
            d,
            m,
            n,
            64,
            num_warps=1,
            matrix_instr_nonkdim=16,
            enable_fp_fusion=False,
        )
        dest = blended
        gain_forget = None
    else:
        gain_forget = torch.bmm(hidden, up.transpose(1, 2), out_dtype=torch.float32)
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
            BLOCK=triton.next_power_of_2(d),
            num_warps=8,
            # The blend is unfused (no FMA), as the reference.
            enable_fp_fusion=False,
        )
    return out

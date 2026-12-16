# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fused 2D complex rotary embedding Triton kernel for ViT attention."""

import torch

from vllm.triton_utils import tl, triton

MAX_FUSED_VIT_ROPE_DIM = 256


@triton.jit(
    do_not_specialize=[
        "S",
        "q_stride_b",
        "q_stride_s",
        "q_stride_h",
        "k_stride_b",
        "k_stride_s",
        "k_stride_h",
    ],
    do_not_specialize_on_alignment=["q_ptr", "k_ptr"],
)
def _fused_vit_complex_rope_kernel(
    q_ptr,
    k_ptr,
    freqs_ptr,
    q_out_ptr,
    k_out_ptr,
    S,
    q_stride_b,
    q_stride_s,
    q_stride_h,
    k_stride_b,
    k_stride_s,
    k_stride_h,
    H_Q: tl.constexpr,
    H_K: tl.constexpr,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    is_k = tl.program_id(1)
    b = tok // S
    s = tok % S

    d = tl.arange(0, BLOCK_D)
    d_mask = d < D
    # Contiguous load of (D,) fp32 pairs -> vectorized split into (cos, sin).
    freqs = tl.load(freqs_ptr + s * D + d, mask=d_mask, other=0.0).to(tl.float32)
    cos, sin = tl.split(tl.reshape(freqs, (BLOCK_D // 2, 2)))

    in_ptr = k_ptr if is_k else q_ptr
    out_ptr = k_out_ptr if is_k else q_out_ptr
    stride_b = k_stride_b if is_k else q_stride_b
    stride_s = k_stride_s if is_k else q_stride_s
    stride_h = k_stride_h if is_k else q_stride_h
    H = H_K if is_k else H_Q

    for h_start in range(0, H, BLOCK_H):
        h = h_start + tl.arange(0, BLOCK_H)
        mask = (h < H)[:, None] & d_mask[None, :]
        in_offs = (
            b * stride_b
            + s * stride_s
            + h.to(tl.int64)[:, None] * stride_h
            + d[None, :]
        )
        x = tl.load(in_ptr + in_offs, mask=mask, other=0.0).to(tl.float32)
        re, im = tl.split(tl.reshape(x, (BLOCK_H, BLOCK_D // 2, 2)))
        out = tl.interleave(
            re * cos[None, :] - im * sin[None, :],
            re * sin[None, :] + im * cos[None, :],
        ).to(out_ptr.dtype.element_ty)

        out_offs = (tok * H + h.to(tl.int64))[:, None] * D + d[None, :]
        tl.store(out_ptr + out_offs, out, mask=mask)


def fused_vit_complex_rope(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 2D complex RoPE to strided `(B, S, H, D)` query and key views."""
    B, S, H_Q, D = xq.shape
    H_K = xk.shape[2]
    assert xk.shape == (B, S, H_K, D)
    assert D % 2 == 0 and D <= MAX_FUSED_VIT_ROPE_DIM
    assert xq.stride(-1) == 1 and xk.stride(-1) == 1
    assert freqs_cis.dtype == torch.float32 and freqs_cis.shape == (S, D // 2, 2)

    q_out = torch.empty((B, S, H_Q, D), dtype=xq.dtype, device=xq.device)
    k_out = torch.empty((B, S, H_K, D), dtype=xk.dtype, device=xk.device)
    num_tokens = B * S
    if num_tokens > 0:
        _fused_vit_complex_rope_kernel[(num_tokens, 2)](
            xq,
            xk,
            freqs_cis.contiguous(),
            q_out,
            k_out,
            S,
            xq.stride(0),
            xq.stride(1),
            xq.stride(2),
            xk.stride(0),
            xk.stride(1),
            xk.stride(2),
            H_Q=H_Q,
            H_K=H_K,
            D=D,
            BLOCK_H=min(16, triton.next_power_of_2(max(H_Q, H_K))),
            BLOCK_D=triton.next_power_of_2(D),
            num_warps=2,
        )
    return q_out, k_out

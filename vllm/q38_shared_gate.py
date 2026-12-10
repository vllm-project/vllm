"""Fused shared-expert gate: y = sigmoid(x @ w_gate) * out, one Triton kernel per call
(Qwen2/3-MoE family). Rounding mirrors the unfused path: gate logit rounded to bf16,
sigmoid rounded to bf16, product rounded to bf16.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _shared_gate_kernel(
    x_ptr,
    w_ptr,
    o_ptr,
    y_ptr,
    H,
    stride_x,
    stride_o,
    stride_y,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    m = tl.program_id(0)
    hb = tl.program_id(1)
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for k0 in range(0, H, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        msk = offs < H
        xv = tl.load(x_ptr + m * stride_x + offs, mask=msk, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + offs, mask=msk, other=0.0).to(tl.float32)
        acc += xv * wv
    g = tl.sum(acc, axis=0).to(tl.bfloat16).to(tl.float32)
    s = (1.0 / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
    offs_h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    mh = offs_h < H
    ov = tl.load(o_ptr + m * stride_o + offs_h, mask=mh, other=0.0).to(tl.float32)
    tl.store(
        y_ptr + m * stride_y + offs_h, (ov * s).to(y_ptr.dtype.element_ty), mask=mh
    )


def shared_gate_mul(
    x: torch.Tensor, w_gate: torch.Tensor, out: torch.Tensor, block_h: int = 1024
) -> torch.Tensor:
    """Use x [M, H] bf16, w_gate [1, H] bf16, out [M, H_out] bf16 (H_out == H for
    Qwen-MoE shared experts).
    """
    M, H = x.shape
    assert out.shape == (M, H) and w_gate.numel() == H
    y = torch.empty_like(out)
    _shared_gate_kernel[(M, triton.cdiv(H, block_h))](
        x,
        w_gate.reshape(-1),
        out,
        y,
        H,
        x.stride(0),
        out.stride(0),
        y.stride(0),
        BLOCK_H=block_h,
        BLOCK_K=1024,
        num_warps=4,
    )
    return y

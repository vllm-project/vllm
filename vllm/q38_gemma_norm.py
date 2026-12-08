"""Q38 P18: one-kernel Gemma RMSNorm for the MTP draft pre-norms (Triton).

GemmaRMSNorm.forward_native builds an fp32 (1 + w) every call and its fp32-weight
rms_norm falls back to ~8 PyTorch kernels; the two MTP pre-norms cost ~25 us per
draft step at M=1. Same math as ir.ops.rms_norm (fp32 x, mean of squares, x *
rsqrt(var + eps), * (1 + w) in fp32, cast once); the (1 + w) vector is built once and
cached.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _gemma_rms_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    stride_x,
    stride_y,
    N: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    o = tl.arange(0, BLOCK)
    m = o < N
    x = tl.load(x_ptr + row * stride_x + o, mask=m, other=0.0).to(tl.float32)
    var = tl.sum(x * x, 0) / N
    y = x * (1.0 / tl.sqrt(var + EPS))
    y = y * tl.load(w_ptr + o, mask=m, other=0.0)
    tl.store(y_ptr + row * stride_y + o, y.to(y_ptr.dtype.element_ty), mask=m)


def gemma_rms_norm(norm, x: torch.Tensor) -> torch.Tensor:
    """norm: a vLLM GemmaRMSNorm module; x: [M, N] with unit inner stride."""
    w32 = getattr(norm, "_q38_w32", None)
    if w32 is None or w32.device != x.device:
        w32 = norm._q38_w32 = (norm.weight.detach().float() + 1.0).contiguous()
    M, N = x.shape
    y = torch.empty_like(x)
    blk = triton.next_power_of_2(N)
    _gemma_rms_kernel[(M,)](
        x,
        w32,
        y,
        x.stride(0),
        y.stride(0),
        N=N,
        EPS=norm.variance_epsilon,
        BLOCK=blk,
        num_warps=8 if blk >= 8192 else 4,
    )
    return y

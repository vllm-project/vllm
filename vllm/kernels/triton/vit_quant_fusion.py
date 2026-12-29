# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused vision-encoder operators: LayerNorm + dynamic per-token FP8 quant,
GELU(tanh) + dynamic per-token FP8 quant, and fused QKV RoPE.

All kernels follow the same rounding / scale arithmetic as the unfused
`LayerNorm` / `nn.GELU(approximate="tanh")` / `scaled_fp8_quant` chain so outputs
match (or stay within float tolerance of) the existing eager path.
"""

import torch

from vllm import envs
from vllm.triton_utils import tl, triton

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = tl.constexpr(448.0)
# min_scaling_factor in csrc/quantization/utils.cuh: 1 / (448 * 512).
FP8_MIN_SCALE = tl.constexpr(1.0 / (448.0 * 512.0))


def vit_fused_ops_enabled() -> bool:
    """Whether the experimental fused ViT operator path is enabled."""
    return envs.VLLM_VIT_FUSED_OPS


@triton.jit
def _fused_add_layer_norm_fp8_token_quant_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    b_ptr,
    q_ptr,
    scale_ptr,
    res_out_ptr,
    eps,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    # Keep the 8-element-per-thread coalesced layout so the mean/var reduction
    # order matches the unfused LayerNorm kernel; an fp8 store alone would pick
    # 16 elements/thread and shift the variance sum by ~1 ULP.
    cols = tl.max_contiguous(tl.multiple_of(cols, 8), 8)
    mask = cols < N
    offs = row * N + cols

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    x += tl.load(res_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # Round back to storage dtype before normalizing to match eager numerics.
    res = x.to(x_ptr.dtype.element_ty)
    tl.store(res_out_ptr + offs, res, mask=mask)

    xf = res.to(tl.float32)
    mean = tl.sum(xf, axis=0) / N
    xc = tl.where(mask, xf - mean, 0.0)
    rstd = tl.rsqrt(tl.sum(xc * xc, axis=0) / N + eps)

    y = xc * rstd
    if w_ptr is not None:
        y *= tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if b_ptr is not None:
        y += tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    # Round to the normed output dtype before quantizing, like the unfused chain.
    y32 = y.to(x_ptr.dtype.element_ty).to(tl.float32)
    token_scale = tl.maximum(
        tl.math.div_rn(tl.max(tl.abs(y32)), FP8_MAX), FP8_MIN_SCALE
    )
    q = tl.clamp(tl.math.div_rn(y32, token_scale), -FP8_MAX, FP8_MAX)
    tl.store(q_ptr + offs, q.to(q_ptr.dtype.element_ty), mask=mask)
    tl.store(scale_ptr + row, token_scale)


def fused_add_layer_norm_fp8_token_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused residual-add + LayerNorm + dynamic per-token FP8 quantization."""
    orig_shape = x.shape
    N = orig_shape[-1]
    assert residual.shape == orig_shape and residual.dtype == x.dtype
    assert x.dtype in (torch.bfloat16, torch.float16)
    x_2d = x.contiguous().view(-1, N)
    res_2d = residual.contiguous().view(-1, N)
    M = x_2d.shape[0]
    q = torch.empty((M, N), dtype=FP8_DTYPE, device=x.device)
    scale = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    res_out = torch.empty_like(x_2d)
    if M == 0:
        return q.view(orig_shape), scale, res_out.view(orig_shape)
    _fused_add_layer_norm_fp8_token_quant_kernel[(M,)](
        x_2d,
        res_2d,
        weight.data if weight is not None else None,
        bias.data if bias is not None else None,
        q,
        scale,
        res_out,
        eps,
        N=N,
        BLOCK_N=triton.next_power_of_2(N),
        num_warps=8 if N >= 3072 else (4 if N >= 512 else 2),
    )
    return q.view(orig_shape), scale, res_out.view(orig_shape)


_GELU_TABLES: dict[torch.device, torch.Tensor] = {}


def _gelu_tanh_bf16_table(device: torch.device) -> torch.Tensor:
    table = _GELU_TABLES.get(device)
    if table is None:
        bits = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16)
        table = torch.nn.functional.gelu(bits.view(torch.bfloat16), approximate="tanh")
        _GELU_TABLES[device] = table
    return table


@triton.jit
def _gelu_tanh_fp8_token_quant_kernel(
    x_ptr,
    table_ptr,
    q_ptr,
    scale_ptr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    offs = row * N + cols

    # Exact deployed bf16 GELU(tanh) values via a 16-bit input lookup table,
    # then dynamic per-token FP8 quantization.
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    idx = v.to(tl.uint16, bitcast=True).to(tl.int32)
    act = tl.load(table_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.where(mask, tl.abs(act), 0.0), axis=0)
    token_scale = tl.maximum(tl.math.div_rn(amax, FP8_MAX), FP8_MIN_SCALE)
    q = tl.clamp(tl.math.div_rn(act, token_scale), -FP8_MAX, FP8_MAX)
    tl.store(q_ptr + offs, q.to(q_ptr.dtype.element_ty), mask=mask)
    tl.store(scale_ptr + row, token_scale)


def gelu_tanh_fp8_token_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused GELU(tanh) + dynamic per-token FP8 quantization (bf16 input)."""
    orig_shape = x.shape
    N = orig_shape[-1]
    assert x.dtype == torch.bfloat16 and x.is_cuda
    x_2d = x.contiguous().view(-1, N)
    M = x_2d.shape[0]
    q = torch.empty((M, N), dtype=FP8_DTYPE, device=x.device)
    scale = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    if M == 0:
        return q.view(orig_shape), scale
    table = _gelu_tanh_bf16_table(x.device)
    _gelu_tanh_fp8_token_quant_kernel[(M,)](
        x_2d,
        table,
        q,
        scale,
        N=N,
        BLOCK_N=triton.next_power_of_2(N),
        num_warps=4,
    )
    return q.view(orig_shape), scale


@triton.jit(do_not_specialize=["S"])
def _fused_qkv_rope_kernel(
    qkv_ptr,
    qk_out_ptr,
    cos_ptr,
    sin_ptr,
    stride_qkv_s,
    S,
    H: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    is_k = tl.program_id(1)

    d = tl.arange(0, BLOCK_D)
    d_mask = d < HALF
    cos = tl.load(cos_ptr + tok * HALF + d, mask=d_mask, other=1.0).to(tl.float32)
    sin = tl.load(sin_ptr + tok * HALF + d, mask=d_mask, other=0.0).to(tl.float32)

    for h_start in range(0, H, BLOCK_H):
        h = h_start + tl.arange(0, BLOCK_H)
        mask = (h < H)[:, None] & d_mask[None, :]
        base = (
            tok * stride_qkv_s
            + is_k * (H * D)
            + h.to(tl.int64)[:, None] * D
            + d[None, :]
        )
        x0 = tl.load(qkv_ptr + base, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(qkv_ptr + base + HALF, mask=mask, other=0.0).to(tl.float32)
        o0 = x0 * cos[None, :] - x1 * sin[None, :]
        o1 = x0 * sin[None, :] + x1 * cos[None, :]
        out_base = (
            is_k * (S * H * D)
            + tok * (H * D)
            + h.to(tl.int64)[:, None] * D
            + d[None, :]
        )
        tl.store(
            qk_out_ptr + out_base,
            o0.to(qk_out_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            qk_out_ptr + out_base + HALF,
            o1.to(qk_out_ptr.dtype.element_ty),
            mask=mask,
        )


def fused_vision_qkv_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply NeoX-style RoPE to the q/k views of a `[S, 1, 3*H*D]` QKV buffer.

    Reads the strided q/k slices directly and writes contiguous q/k tensors of
    shape `[1, S, H, D]`, avoiding the intermediate qk contiguous copy and the
    generic rotary kernel.
    """
    assert x.dim() == 3 and x.shape[1] == 1 and x.is_contiguous()
    S, _, total = x.shape
    D = total // (3 * num_heads)
    HALF = cos.shape[-1]
    assert x.dtype == cos.dtype == sin.dtype
    assert 3 * num_heads * D == total and 2 * HALF == D
    cos = cos.contiguous()
    sin = sin.contiguous()
    qk = torch.empty((2, S, num_heads, D), dtype=x.dtype, device=x.device)
    _fused_qkv_rope_kernel[(S, 2)](
        x,
        qk,
        cos,
        sin,
        x.stride(0),
        S=S,
        H=num_heads,
        D=D,
        HALF=HALF,
        BLOCK_H=min(16, triton.next_power_of_2(num_heads)),
        BLOCK_D=triton.next_power_of_2(HALF),
        num_warps=4,
    )
    return qk[0].unsqueeze(0), qk[1].unsqueeze(0)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused MXFP8 gate_up GEMM + SwiGLU + MXFP8 activation quant (gfx950).

One launch computes both halves of an MXFP8 gate_up projection, applies
``silu(gate) * up`` and quantizes the result to MXFP8 (e4m3 values, row-major
E8M0 scales per 32 columns) for a following MXFP8 down projection. The
arithmetic matches the separate gate_up linear, ``SiluAndMul`` and
``mxfp8_e4m3_quantize`` when the GEMM K tile matches.
"""

import torch

from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_SCALE_DTYPE,
    MXFP8_VALUE_DTYPE,
    mxfp8_e4m3_quantize,
)
from vllm.triton_utils import tl, triton

_FP8_MAX = float(torch.finfo(MXFP8_VALUE_DTYPE).max)
_TINY = float(torch.finfo(torch.float32).tiny)


@triton.jit
def _mxfp8_gateup_swiglu_kernel(
    x_ptr,
    xs_ptr,
    w_ptr,
    ws_ptr,
    out_ptr,
    os_ptr,
    M,
    N,
    K: tl.constexpr,
    stride_xm,
    stride_xk,
    stride_xsm,
    stride_xsk,
    stride_wn,
    stride_wk,
    stride_wsn,
    stride_wsk,
    stride_om,
    stride_on,
    stride_osm,
    stride_osk,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    FP8_MAX: tl.constexpr,
    TINY: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_sk = tl.arange(0, BLOCK_K // 32)
    m_mask = offs_m < M
    n_mask = offs_n < N
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    xs_ptrs = xs_ptr + offs_m[:, None] * stride_xsm + offs_sk[None, :] * stride_xsk
    wg_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
    wsg_ptrs = ws_ptr + offs_n[:, None] * stride_wsn + offs_sk[None, :] * stride_wsk
    wu_ptrs = (
        w_ptr + (N + offs_n)[:, None] * stride_wn + offs_k[None, :] * stride_wk
    )
    wsu_ptrs = (
        ws_ptr + (N + offs_n)[:, None] * stride_wsn + offs_sk[None, :] * stride_wsk
    )
    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        xs = tl.load(xs_ptrs, mask=m_mask[:, None], other=0)
        wg = tl.load(wg_ptrs, mask=n_mask[:, None], other=0.0)
        wsg = tl.load(wsg_ptrs, mask=n_mask[:, None], other=0)
        wu = tl.load(wu_ptrs, mask=n_mask[:, None], other=0.0)
        wsu = tl.load(wsu_ptrs, mask=n_mask[:, None], other=0)
        acc_g += tl.dot_scaled(x, xs, "e4m3", wg.T, wsg, "e4m3")
        acc_u += tl.dot_scaled(x, xs, "e4m3", wu.T, wsu, "e4m3")
        x_ptrs += BLOCK_K * stride_xk
        xs_ptrs += (BLOCK_K // 32) * stride_xsk
        wg_ptrs += BLOCK_K * stride_wk
        wsg_ptrs += (BLOCK_K // 32) * stride_wsk
        wu_ptrs += BLOCK_K * stride_wk
        wsu_ptrs += (BLOCK_K // 32) * stride_wsk
    g = acc_g.to(tl.bfloat16).to(tl.float32)
    u = acc_u.to(tl.bfloat16).to(tl.float32)
    y = (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16)
    yb = tl.reshape(y.to(tl.float32), (BLOCK_M, BLOCK_N // 32, 32))
    amax = tl.maximum(tl.max(tl.abs(yb), axis=2), TINY)
    sb = tl.ceil(tl.log2(amax / FP8_MAX)) + 127.0
    sb = tl.minimum(tl.maximum(sb, 0.0), 254.0)
    q = tl.reshape(yb * tl.exp2(127.0 - sb)[:, :, None], (BLOCK_M, BLOCK_N))
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        q.to(out_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )
    offs_b = pid_n * (BLOCK_N // 32) + tl.arange(0, BLOCK_N // 32)
    tl.store(
        os_ptr + offs_m[:, None] * stride_osm + offs_b[None, :] * stride_osk,
        sb.to(os_ptr.dtype.element_ty),
        mask=m_mask[:, None] & (offs_b[None, :] < N // 32),
    )


def _select_cfg(M: int, N: int, K: int) -> tuple[int, int, int, int, int]:
    if M <= 64:
        return 16, 64, 1024, 4, 2
    return 64, 64, 256, 4, 2


def mxfp8_gateup_swiglu(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    cfg: tuple[int, int, int, int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` bf16 [M, K], gate_up MXFP8 weight [2N, K] -> MXFP8 [M, N]."""
    assert x.dim() == 2 and x.dtype == torch.bfloat16 and x.is_contiguous()
    assert weight.dim() == 2 and weight.dtype == MXFP8_VALUE_DTYPE
    M, K = x.shape
    N = weight.shape[0] // 2
    assert weight.shape == (2 * N, K)
    assert weight_scale.shape == (2 * N, K // MXFP8_BLOCK_SIZE)
    assert N % MXFP8_BLOCK_SIZE == 0 and K % 128 == 0
    xq, xs = mxfp8_e4m3_quantize(x)
    q = torch.empty((M, N), dtype=MXFP8_VALUE_DTYPE, device=x.device)
    s = torch.empty(
        (M, N // MXFP8_BLOCK_SIZE), dtype=MXFP8_SCALE_DTYPE, device=x.device
    )
    if M == 0:
        return q, s
    bm, bn, bk, warps, stages = cfg or _select_cfg(M, N, K)
    assert K % bk == 0 and N % bn == 0
    grid = (triton.cdiv(M, bm), N // bn)
    _mxfp8_gateup_swiglu_kernel[grid](
        xq,
        xs,
        weight,
        weight_scale,
        q,
        s,
        M,
        N,
        K,
        xq.stride(0),
        xq.stride(1),
        xs.stride(0),
        xs.stride(1),
        weight.stride(0),
        weight.stride(1),
        weight_scale.stride(0),
        weight_scale.stride(1),
        q.stride(0),
        q.stride(1),
        s.stride(0),
        s.stride(1),
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        FP8_MAX=_FP8_MAX,
        TINY=_TINY,
        num_warps=warps,
        num_stages=stages,
    )
    return q, s

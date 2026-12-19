# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused Gemma-style RMSNorm for AMD ROCm via Triton.

Gemma RMSNorm = normalize(x) * (1 + weight), computed in fp32. FlashInfer's
`gemma_rmsnorm` / `gemma_fused_add_rmsnorm` CUDA kernels are unavailable on
ROCm, so the AMD path previously used a ~8-op PyTorch sequence (float cast, add,
pow, mean, rsqrt, two muls, cast) — each a separate kernel launch materializing
fp32 intermediates. These kernels collapse that into a single pass per row.

Entry points:
  * `gemma_rmsnorm(x, w, eps)`                 -> normalized tensor
  * `gemma_fused_add_rmsnorm(x, res, w, eps)`  -> (normalized, x + res)
  * `gemma_fused_add_rmsnorm_mxfp8(x, res, w, eps)`
        -> (MXFP8 values, E8M0 scales, x + res): the fused add + norm with the
           per-32-block MXFP8 activation quant as an epilogue, so a following
           MXFP8 linear need not quantize its input again.
  * `gemma_fused_add_rmsnorm_mxfp8_and_bf16(x, res, w, eps)`
        -> (MXFP8 values, E8M0 scales, normed, x + res): the same, plus the
           normed rows in the input dtype for consumers that cannot take MXFP8.
  * `gemma_fused_add_rmsnorm_fp8_group_quant(x, res, w, eps)`
        -> (FP8 values, fp32 scales, x + res): the fused add + norm with the
           dynamic per-group-128 FP8 activation quant of a following AITER
           block-FP8 linear as an epilogue (row-major `[M, N // 128]` scales).
  * `gemma_fused_add_rmsnorm_fp8_group_quant_and_bf16(x, res, w, eps)`
        -> (FP8 values, fp32 scales, normed, x + res): the same, plus the
           normed rows in the input dtype.

Both normalize over the last dim and broadcast `weight` (shape [N]) over it,
so they serve both the full-hidden norms (input/post-attn/final) and the
per-head q_norm/k_norm (N == head_dim). Inputs may be non-contiguous views
(e.g. `qkv.split` slices); strides are passed through and outputs are written
contiguous.
"""

from typing import Literal, overload

import torch

from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_SCALE_DTYPE,
    MXFP8_VALUE_DTYPE,
)
from vllm.triton_utils import tl, triton

FP8_GROUP_SIZE = 128
FP8_GROUP_VALUE_DTYPE = torch.float8_e4m3fn
# AITER's kAmaxFloor (csrc/include/quant_amax_floor.h), the floor its dynamic
# quantizers give a group's absolute maximum, so all-zero groups agree too.
FP8_GROUP_AMAX_FLOOR = 1e-10


@triton.jit
def _gemma_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    n_cols,
    stride_row,
    stride_col,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_row + cols * stride_col, mask=mask, other=0.0).to(
        tl.float32
    )
    var = tl.sum(x * x, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    out = x * rstd * (1.0 + w)
    tl.store(
        out_ptr + row * n_cols + cols,
        out.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _gemma_fused_add_rmsnorm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    res_out_ptr,
    scale_ptr,
    bf16_out_ptr,
    n_cols,
    stride_xrow,
    stride_xcol,
    stride_rrow,
    stride_rcol,
    eps,
    BLOCK_N: tl.constexpr,
    QUANT_MXFP8: tl.constexpr,
    ALSO_BF16: tl.constexpr,
    FP8_MAX: tl.constexpr,
    TINY: tl.constexpr,
    QUANT_FP8_G128: tl.constexpr,
    INV_FP8_MAX: tl.constexpr,
    AMAX_FLOOR: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    x = tl.load(
        x_ptr + row * stride_xrow + cols * stride_xcol, mask=mask, other=0.0
    ).to(tl.float32)
    r = tl.load(
        res_ptr + row * stride_rrow + cols * stride_rcol, mask=mask, other=0.0
    ).to(tl.float32)
    s = x + r
    # residual_out is the pre-norm sum (consumed by the next layer's add).
    tl.store(
        res_out_ptr + row * n_cols + cols,
        s.to(res_out_ptr.dtype.element_ty),
        mask=mask,
    )
    var = tl.sum(s * s, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    out = s * rstd * (1.0 + w)
    if ALSO_BF16:
        # The bf16 normed row too, for consumers that cannot take the
        # quantized input.
        tl.store(
            bf16_out_ptr + row * n_cols + cols,
            out.to(bf16_out_ptr.dtype.element_ty),
            mask=mask,
        )
    if QUANT_MXFP8:
        # Same math as mxfp8_e4m3_quantize on the input-dtype normed row, so
        # the result is bit-identical to norm -> bf16 -> quant.
        y = tl.reshape(
            out.to(x_ptr.dtype.element_ty).to(tl.float32), (BLOCK_N // 32, 32)
        )
        amax = tl.maximum(tl.max(tl.abs(y), axis=1), TINY)
        sb = tl.ceil(tl.log2(amax / FP8_MAX)) + 127.0
        sb = tl.minimum(tl.maximum(sb, 0.0), 254.0)
        # exp2(sb - 127) is subnormal at sb == 0 and flushes to zero on CDNA, so
        # scale by the (exact, normal) reciprocal instead of dividing.
        q = y * tl.exp2(127.0 - sb)[:, None]
        tl.store(
            out_ptr + row * n_cols + cols,
            tl.reshape(q, (BLOCK_N,)).to(out_ptr.dtype.element_ty),
            mask=mask,
        )
        blocks = tl.arange(0, BLOCK_N // 32)
        tl.store(
            scale_ptr + row * (n_cols // 32) + blocks,
            sb.to(scale_ptr.dtype.element_ty),
            mask=blocks < n_cols // 32,
        )
    elif QUANT_FP8_G128:
        # AITER's dynamic per-group FP8 quant on the input-dtype normed row:
        # scale = max(amax, AMAX_FLOOR) * fp32(1 / FP8_MAX), codes =
        # sat(y * (1 / scale)) rounded to nearest even. Bit-identical to
        # norm -> bf16 -> QuantFP8 on AITER (group 128).
        y = tl.reshape(
            out.to(x_ptr.dtype.element_ty).to(tl.float32), (BLOCK_N // 128, 128)
        )
        amax = tl.maximum(tl.max(tl.abs(y), axis=1), AMAX_FLOOR)
        sc = amax * INV_FP8_MAX
        inv = tl.math.div_rn(1.0, sc)
        q = tl.minimum(tl.maximum(y * inv[:, None], -FP8_MAX), FP8_MAX)
        tl.store(
            out_ptr + row * n_cols + cols,
            tl.reshape(q, (BLOCK_N,)).to(out_ptr.dtype.element_ty),
            mask=mask,
        )
        groups = tl.arange(0, BLOCK_N // 128)
        tl.store(
            scale_ptr + row * (n_cols // 128) + groups,
            sc,
            mask=groups < n_cols // 128,
        )
    else:
        tl.store(
            out_ptr + row * n_cols + cols,
            out.to(out_ptr.dtype.element_ty),
            mask=mask,
        )


def _num_warps(block_n: int) -> int:
    if block_n >= 4096:
        return 16
    if block_n >= 1024:
        return 8
    return 4


def gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_shape = x.shape
    n = orig_shape[-1]
    x2 = x.reshape(-1, n)
    m = x2.shape[0]
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    block_n = triton.next_power_of_2(n)
    _gemma_rmsnorm_kernel[(m,)](
        x2,
        weight,
        out,
        n,
        x2.stride(0),
        x2.stride(1),
        eps,
        BLOCK_N=block_n,
        num_warps=_num_warps(block_n),
    )
    return out.reshape(orig_shape)


def gemma_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    out, _, res_out = _gemma_fused_add_rmsnorm(x, residual, weight, eps, False)
    return out.reshape(x.shape), res_out


def gemma_fused_add_rmsnorm_mxfp8(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`gemma_fused_add_rmsnorm` with the normed output quantized to MXFP8.

    Bit-identical to `mxfp8_e4m3_quantize(gemma_fused_add_rmsnorm(...)[0])`.

    Returns:
        `(x_q, x_scale, residual_out)`: `x_q` float8_e4m3fn `[M, N]` and
        `x_scale` uint8 E8M0 `[M, N // 32]` (row-major, not swizzled), with
        the leading dims of `x` flattened into `M`; `residual_out` has
        the shape of `x`.

    """
    n = x.shape[-1]
    assert n % MXFP8_BLOCK_SIZE == 0, (
        f"MXFP8 needs the hidden size to be a multiple of {MXFP8_BLOCK_SIZE}, got {n}"
    )
    x_q, x_scale, res_out = _gemma_fused_add_rmsnorm(x, residual, weight, eps, True)
    assert x_scale is not None
    return x_q, x_scale, res_out


def gemma_fused_add_rmsnorm_mxfp8_and_bf16(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`gemma_fused_add_rmsnorm_mxfp8` that also writes the bf16 normed row.

    For a norm whose output feeds both an MXFP8 linear and bf16 consumers (the
    MoE router and routed experts next to the shared expert's gate_up_proj).

    Returns:
        `(x_q, x_scale, normed, residual_out)`; `normed` is bit-identical
        to `gemma_fused_add_rmsnorm(...)[0]`.

    """
    n = x.shape[-1]
    assert n % MXFP8_BLOCK_SIZE == 0, (
        f"MXFP8 needs the hidden size to be a multiple of {MXFP8_BLOCK_SIZE}, got {n}"
    )
    x_q, x_scale, res_out, normed = _gemma_fused_add_rmsnorm(
        x, residual, weight, eps, True, also_bf16=True
    )
    assert x_scale is not None and normed is not None
    return x_q, x_scale, normed.reshape(x.shape), res_out


def gemma_fused_add_rmsnorm_fp8_group_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`gemma_fused_add_rmsnorm` with the normed output quantized to FP8 per
    group of 128 columns (dynamic, fp32 scales).

    Bit-identical to `gemma_fused_add_rmsnorm(...)[0]` quantized by AITER's
    per-1x128 group quant (`rocm_aiter_ops.group_fp8_quant`).

    Returns:
        `(x_q, x_scale, residual_out)`: `x_q` float8_e4m3fn `[M, N]` and
        `x_scale` fp32 `[M, N // 128]` (row-major, as AITER's block-FP8 GEMMs
        read it), with the leading dims of `x` flattened into `M`;
        `residual_out` has the shape of `x`.

    """
    n = x.shape[-1]
    assert n % FP8_GROUP_SIZE == 0, (
        f"FP8 group quant needs the hidden size to be a multiple of "
        f"{FP8_GROUP_SIZE}, got {n}"
    )
    x_q, x_scale, res_out = _gemma_fused_add_rmsnorm(
        x, residual, weight, eps, False, quant_fp8_g128=True
    )
    assert x_scale is not None
    return x_q, x_scale, res_out


def gemma_fused_add_rmsnorm_fp8_group_quant_and_bf16(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`gemma_fused_add_rmsnorm_fp8_group_quant` that also writes the bf16
    normed row, for a norm whose output also feeds a bf16 consumer.

    Returns:
        `(x_q, x_scale, normed, residual_out)`; `normed` is bit-identical
        to `gemma_fused_add_rmsnorm(...)[0]`.

    """
    n = x.shape[-1]
    assert n % FP8_GROUP_SIZE == 0, (
        f"FP8 group quant needs the hidden size to be a multiple of "
        f"{FP8_GROUP_SIZE}, got {n}"
    )
    x_q, x_scale, res_out, normed = _gemma_fused_add_rmsnorm(
        x, residual, weight, eps, False, also_bf16=True, quant_fp8_g128=True
    )
    assert x_scale is not None and normed is not None
    return x_q, x_scale, normed.reshape(x.shape), res_out


@overload
def _gemma_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    quant_mxfp8: bool,
    also_bf16: Literal[False] = False,
    quant_fp8_g128: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]: ...


@overload
def _gemma_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    quant_mxfp8: bool,
    also_bf16: Literal[True],
    quant_fp8_g128: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]: ...


def _gemma_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    quant_mxfp8: bool,
    also_bf16: bool = False,
    quant_fp8_g128: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]
):
    assert not (quant_mxfp8 and quant_fp8_g128)
    orig_shape = x.shape
    n = orig_shape[-1]
    x2 = x.reshape(-1, n)
    r2 = residual.reshape(-1, n)
    m = x2.shape[0]
    if quant_mxfp8:
        out_dtype = MXFP8_VALUE_DTYPE
        scale = torch.empty(
            (m, n // MXFP8_BLOCK_SIZE), dtype=MXFP8_SCALE_DTYPE, device=x.device
        )
    elif quant_fp8_g128:
        out_dtype = FP8_GROUP_VALUE_DTYPE
        scale = torch.empty(
            (m, n // FP8_GROUP_SIZE), dtype=torch.float32, device=x.device
        )
    else:
        out_dtype = x.dtype
        scale = None
    out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    res_out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    normed = torch.empty((m, n), dtype=x.dtype, device=x.device) if also_bf16 else None
    block_n = triton.next_power_of_2(n)
    fp8_dtype = FP8_GROUP_VALUE_DTYPE if quant_fp8_g128 else MXFP8_VALUE_DTYPE
    fp8_max = float(torch.finfo(fp8_dtype).max)
    _gemma_fused_add_rmsnorm_kernel[(m,)](
        x2,
        r2,
        weight,
        out,
        res_out,
        scale,
        normed,
        n,
        x2.stride(0),
        x2.stride(1),
        r2.stride(0),
        r2.stride(1),
        eps,
        BLOCK_N=block_n,
        QUANT_MXFP8=quant_mxfp8,
        ALSO_BF16=also_bf16,
        FP8_MAX=fp8_max,
        TINY=float(torch.finfo(torch.float32).tiny),
        QUANT_FP8_G128=quant_fp8_g128,
        INV_FP8_MAX=1.0 / fp8_max,
        AMAX_FLOOR=FP8_GROUP_AMAX_FLOOR,
        num_warps=_num_warps(block_n),
    )
    if also_bf16:
        return out, scale, res_out.reshape(orig_shape), normed
    return out, scale, res_out.reshape(orig_shape)

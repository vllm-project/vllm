# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused Triton kernels for DiffusionGemma self-conditioning MLP."""

from __future__ import annotations

from typing import Any

import torch

from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
    triton_kernel_dispatcher_with_warmup,
)
from vllm.triton_utils import HAS_TRITON, tl, tldevice, triton

SUPPORTED_SC_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _sc_num_warps(block_h: int) -> int:
    if block_h <= 1024:
        return 4
    if block_h <= 4096:
        return 8
    return 16


def _sc_warmup_dims(vllm_config: Any) -> tuple[int, int, torch.dtype] | None:
    if not HAS_TRITON:
        return None
    model_config = vllm_config.model_config
    text_config = getattr(model_config, "hf_text_config", None)
    if text_config is None:
        return None
    h = text_config.hidden_size
    dtype = model_config.dtype
    if not (0 < h <= 16384) or dtype not in SUPPORTED_SC_DTYPES:
        return None
    hf_config = getattr(model_config, "hf_config", None)
    inter_size = (
        getattr(hf_config, "self_conditioning_size", None)
        or text_config.intermediate_size
    )
    return h, inter_size, dtype


def _sc_rmsnorm_warmup_inputs(vllm_config: Any) -> list[dict[str, Any]]:
    dims = _sc_warmup_dims(vllm_config)
    if dims is None:
        return []
    h, _, dtype = dims
    block_h = triton.next_power_of_2(h)
    num_warps = _sc_num_warps(block_h)
    cast_variants = (False,) if dtype == torch.float32 else (False, True)
    return [
        {
            "grid": (2,),
            "x_ptr": TritonWarmupTensor(
                torch.float32 if cast_first else dtype, shape=(2, h)
            ),
            "w_ptr": TritonWarmupTensor(dtype, shape=(h,)),
            "out_ptr": TritonWarmupTensor(dtype, shape=(2, h)),
            "stride_x_m": h,
            "stride_x_h": 1,
            "stride_w": 1,
            "stride_out_m": h,
            "stride_out_h": 1,
            "H": h,
            "eps": 1e-6,
            "BLOCK_H": block_h,
            "CAST_INPUT_FIRST": cast_first,
            "num_warps": num_warps,
        }
        for cast_first in cast_variants
    ]


def _gelu_tanh_and_mul_warmup_inputs(vllm_config: Any) -> list[dict[str, Any]]:
    dims = _sc_warmup_dims(vllm_config)
    if dims is None or dims[1] <= 0:
        return []
    _, inter_size, dtype = dims
    block_i = 1024
    return [
        {
            "grid": (2, triton.cdiv(inter_size, block_i)),
            "gate_up_ptr": TritonWarmupTensor(dtype, shape=(2, 2 * inter_size)),
            "out_ptr": TritonWarmupTensor(dtype, shape=(2, inter_size)),
            "stride_m": 2 * inter_size,
            "stride_out_m": inter_size,
            "inter_size": inter_size,
            "BLOCK_I": block_i,
        }
    ]


def _sc_add_rmsnorm_warmup_inputs(vllm_config: Any) -> list[dict[str, Any]]:
    dims = _sc_warmup_dims(vllm_config)
    if dims is None:
        return []
    h, _, dtype = dims
    block_h = triton.next_power_of_2(h)
    return [
        {
            "grid": (2,),
            "inp_ptr": TritonWarmupTensor(dtype, shape=(2, h)),
            "sig_ptr": TritonWarmupTensor(dtype, shape=(2, h)),
            "out_ptr": TritonWarmupTensor(dtype, shape=(2, h)),
            "stride_inp_m": h,
            "stride_inp_h": 1,
            "stride_sig_m": h,
            "stride_sig_h": 1,
            "stride_out_m": h,
            "stride_out_h": 1,
            "H": h,
            "eps": 1e-6,
            "BLOCK_H": block_h,
            "num_warps": _sc_num_warps(block_h),
        }
    ]


@triton_kernel_dispatcher_with_warmup(warmup_inputs=_sc_rmsnorm_warmup_inputs)
@triton.jit
def _sc_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    stride_x_m,
    stride_x_h,
    stride_w,
    stride_out_m,
    stride_out_h,
    H: int,
    eps: float,
    BLOCK_H: tl.constexpr,
    CAST_INPUT_FIRST: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    offs_h = tl.arange(0, BLOCK_H)
    offs_h_i64 = offs_h.to(tl.int64)
    mask = offs_h < H
    x_ptrs = x_ptr + row_idx * stride_x_m + offs_h_i64 * stride_x_h
    x_val = tl.load(x_ptrs, mask=mask, other=0.0)
    if CAST_INPUT_FIRST:
        x_f = x_val.to(out_ptr.dtype.element_ty).to(tl.float32)
    else:
        x_f = x_val.to(tl.float32)
    w_val = tl.load(w_ptr + offs_h_i64 * stride_w, mask=mask, other=0.0)
    var = tl.sum(x_f * x_f, axis=0) / H
    rstd = tl.rsqrt(var + eps)
    y = (x_f * rstd).to(w_val.dtype) * w_val
    out_ptrs = out_ptr + row_idx * stride_out_m + offs_h_i64 * stride_out_h
    tl.store(out_ptrs, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton_kernel_dispatcher_with_warmup(warmup_inputs=_gelu_tanh_and_mul_warmup_inputs)
@triton.jit
def _gelu_tanh_and_mul_kernel(
    gate_up_ptr,
    out_ptr,
    stride_m,
    stride_out_m,
    inter_size: int,
    BLOCK_I: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    col_block_idx = tl.program_id(1)
    offs_i = col_block_idx * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_i_i64 = offs_i.to(tl.int64)
    mask = offs_i < inter_size
    g = tl.load(gate_up_ptr + row_idx * stride_m + offs_i_i64, mask=mask, other=0.0).to(
        tl.float32
    )
    u = tl.load(
        gate_up_ptr + row_idx * stride_m + inter_size + offs_i_i64,
        mask=mask,
        other=0.0,
    )
    inner = 0.7978845608028654 * (g + 0.044715 * g * g * g)
    gelu_g = (0.5 * g * (1.0 + tldevice.tanh(inner))).to(u.dtype)
    res = gelu_g * u
    tl.store(out_ptr + row_idx * stride_out_m + offs_i_i64, res, mask=mask)


@triton_kernel_dispatcher_with_warmup(warmup_inputs=_sc_add_rmsnorm_warmup_inputs)
@triton.jit
def _sc_add_rmsnorm_kernel(
    inp_ptr,
    sig_ptr,
    out_ptr,
    stride_inp_m,
    stride_inp_h,
    stride_sig_m,
    stride_sig_h,
    stride_out_m,
    stride_out_h,
    H: int,
    eps: float,
    BLOCK_H: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    offs_h = tl.arange(0, BLOCK_H)
    offs_h_i64 = offs_h.to(tl.int64)
    mask = offs_h < H
    inp = tl.load(
        inp_ptr + row_idx * stride_inp_m + offs_h_i64 * stride_inp_h,
        mask=mask,
        other=0.0,
    )
    sig = tl.load(
        sig_ptr + row_idx * stride_sig_m + offs_h_i64 * stride_sig_h,
        mask=mask,
        other=0.0,
    )
    s = (inp + sig).to(tl.float32)
    var = tl.sum(s * s, axis=0) / H
    rstd = tl.rsqrt(var + eps)
    res = (s * rstd).to(inp.dtype)
    tl.store(
        out_ptr + row_idx * stride_out_m + offs_h_i64 * stride_out_h, res, mask=mask
    )


def sc_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Apply scaled RMSNorm with optional in-register input cast to `out_dtype`."""
    m, h = x.shape
    out = torch.empty((m, h), device=x.device, dtype=out_dtype)
    block_h = triton.next_power_of_2(h)
    _sc_rmsnorm_kernel[(m,)](
        x,
        weight,
        out,
        x.stride(0),
        x.stride(1),
        weight.stride(0),
        out.stride(0),
        out.stride(1),
        h,
        eps,
        BLOCK_H=block_h,
        CAST_INPUT_FIRST=x.dtype != out_dtype,
        num_warps=_sc_num_warps(block_h),
    )
    return out


def gelu_tanh_and_mul(gate_up: torch.Tensor) -> torch.Tensor:
    """Apply fused GELU(tanh) * up on a packed `[M, 2 * inter_size]` tensor."""
    m = gate_up.shape[0]
    inter_size = gate_up.shape[-1] // 2
    if inter_size == 0:
        return torch.empty((m, 0), device=gate_up.device, dtype=gate_up.dtype)
    out = torch.empty((m, inter_size), device=gate_up.device, dtype=gate_up.dtype)
    block_i = 1024
    _gelu_tanh_and_mul_kernel[(m, triton.cdiv(inter_size, block_i))](
        gate_up,
        out,
        gate_up.stride(0),
        out.stride(0),
        inter_size,
        BLOCK_I=block_i,
    )
    return out


def sc_add_rmsnorm(
    inp: torch.Tensor,
    sig: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Apply fused residual add + unscaled RMSNorm on `[M, H]` tensors."""
    m, h = inp.shape
    out = torch.empty((m, h), device=inp.device, dtype=inp.dtype)
    block_h = triton.next_power_of_2(h)
    _sc_add_rmsnorm_kernel[(m,)](
        inp,
        sig,
        out,
        inp.stride(0),
        inp.stride(1),
        sig.stride(0),
        sig.stride(1),
        out.stride(0),
        out.stride(1),
        h,
        eps,
        BLOCK_H=block_h,
        num_warps=_sc_num_warps(block_h),
    )
    return out


def register_self_conditioning_warmup() -> None:
    """Register self-conditioning Triton kernels with the active JIT warmup registry."""
    _sc_rmsnorm_kernel.register_warmup()
    _gelu_tanh_and_mul_kernel.register_warmup()
    _sc_add_rmsnorm_kernel.register_warmup()

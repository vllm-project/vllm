# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA1's residual scaling + RMSNorm and the GEMV that consumes the normed
rows (the CCA input projection) as one HIP launch on gfx950 (norm_gemv.hip),
for decode steps of up to MAX_ROWS rows: at one row the two launches it
replaces cost about three times its weight read."""

import ctypes
import functools

import torch

from . import hip

HIDDEN = 2048
MAX_ROWS = 4


@functools.cache
def _library() -> ctypes.CDLL:
    lib = hip.load_library("norm_gemv")
    p, i32, i64, f32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_long, ctypes.c_float
    lib.zaya_norm_gemv_forward.argtypes = [
        p,
        i64,
        p,
        p,
        p,
        p,
        p,
        p,
        f32,
        p,
        p,
        i32,
        p,
        i64,
        p,
        p,
        i64,
        i32,
        p,
    ]
    lib.zaya_norm_gemv_forward.restype = i32
    return lib


def supports(params: list[torch.Tensor], weight: torch.Tensor) -> bool:
    """`params`: the residual scaling's x bias, x scale, residual bias,
    residual scale and the norm weight (`ZayaResidualScaling.params`)."""
    return (
        len(params) == 5
        and all(
            p.dtype == torch.bfloat16 and p.is_contiguous() and p.shape == (HIDDEN,)
            for p in params
        )
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and weight.dim() == 2
        and weight.shape[1] == HIDDEN
    )


def norm_gemv(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    params: list[torch.Tensor],
    eps: float,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    store_normed: bool = False,
) -> tuple[torch.Tensor, ...]:
    """`(normed @ weight.T + bias, new residual)` for `hidden_states` [M, H]
    (BF16) and the fp32 `residual` [M, H], M <= MAX_ROWS, as
    `ZayaResidualScaling` followed by the linear layer computes them; with
    `store_normed`, also the normed rows."""
    num_rows = hidden_states.shape[0]
    assert 0 < num_rows <= MAX_ROWS and hidden_states.shape[1] == HIDDEN
    assert hidden_states.dtype == torch.bfloat16
    if hidden_states.stride(1) != 1 or hidden_states.stride(0) % 8:
        hidden_states = hidden_states.contiguous()
    residual = residual.contiguous()
    assert residual.dtype == torch.float32 and residual.shape == hidden_states.shape
    assert bias is None or (bias.dtype == torch.bfloat16 and bias.is_contiguous())
    out = hidden_states.new_empty(num_rows, weight.shape[0])
    residual_out = torch.empty_like(residual)
    normed = torch.empty_like(hidden_states) if store_normed else None
    hip.check(
        _library().zaya_norm_gemv_forward(
            hip.ptr(hidden_states),
            hidden_states.stride(0),
            hip.ptr(residual),
            *(hip.ptr(p) for p in params),
            eps,
            hip.ptr(weight),
            hip.ptr(bias),
            weight.shape[0],
            hip.ptr(out),
            out.stride(0),
            hip.ptr(residual_out),
            hip.ptr(normed),
            normed.stride(0) if normed is not None else 0,
            num_rows,
            hip.stream(),
        ),
        "gfx950 norm + GEMV",
    )
    if normed is not None:
        return out, residual_out, normed
    return out, residual_out

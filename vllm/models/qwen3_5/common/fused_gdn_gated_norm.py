# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8StaticTensorSym,
)
from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
    calc_rows_per_block,
)
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.model_executor.layers.linear import LinearBase


@triton.jit(do_not_specialize=["M"])
def _fused_gdn_gated_rms_norm_kernel(
    x_ptr,
    z_ptr,
    w_ptr,
    out_ptr,
    scale_ptr,
    stride_x_tok,
    stride_z_tok,
    stride_out_tok,
    M,  # number of tokens
    eps,
    N: tl.constexpr,  # head_v_dim
    BLOCK_N: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    ACTIVATION: tl.constexpr,
    QUANT_MODE: tl.constexpr,
):
    """FLA-equivalent per-head gated RMS norm with token-strided z."""
    row_start = tl.program_id(0).to(tl.int64) * ROWS_PER_BLOCK
    head = tl.program_id(1)

    rows = row_start + tl.arange(0, ROWS_PER_BLOCK)
    cols = tl.arange(0, BLOCK_N)
    row_mask = rows[:, None] < M
    col_mask = cols[None, :] < N
    mask = row_mask & col_mask

    x_ptrs = x_ptr + rows[:, None] * stride_x_tok + head * N + cols[None, :]
    z_ptrs = z_ptr + rows[:, None] * stride_z_tok + head * N + cols[None, :]

    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)

    if not NORM_BEFORE_GATE:
        z = tl.load(z_ptrs, mask=mask, other=0.0).to(tl.float32)
        if ACTIVATION == "swish" or ACTIVATION == "silu":
            x *= z * tl.sigmoid(z)
        elif ACTIVATION == "sigmoid":
            x *= tl.sigmoid(z)

    xbar = tl.where(mask, x, 0.0)
    var = tl.sum(xbar * xbar, axis=1) / N
    rstd = tl.rsqrt(var + eps)

    w = tl.load(w_ptr + cols, mask=cols < N, other=0.0).to(tl.float32)
    y = x * rstd[:, None] * w[None, :]

    if NORM_BEFORE_GATE:
        z = tl.load(z_ptrs, mask=mask, other=0.0).to(tl.float32)
        if ACTIVATION == "swish" or ACTIVATION == "silu":
            y *= z * tl.sigmoid(z)
        elif ACTIVATION == "sigmoid":
            y *= tl.sigmoid(z)

    out_ptrs = out_ptr + rows[:, None] * stride_out_tok + head * N + cols[None, :]
    if QUANT_MODE != "none":
        # Match quantization of the materialized norm output.
        y = y.to(x_ptr.dtype.element_ty).to(tl.float32)
        if QUANT_MODE == "fp8_static":
            inv_scale = tl.math.div_rn(1.0, tl.load(scale_ptr))
        elif QUANT_MODE == "fp8_group128":
            # Each token/head pair is one group of 128 values.
            amax = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-10)
            group_scale = tl.math.div_rn(amax, 448.0)
            tl.store(scale_ptr + head * M + rows, group_scale, mask=rows < M)
            inv_scale = tl.math.div_rn(1.0, group_scale)[:, None]
        y = tl.clamp(y * inv_scale, -448.0, 448.0)
    tl.store(out_ptrs, y.to(out_ptr.dtype.element_ty), mask=mask)


def fused_gdn_gated_rms_norm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    eps: float,
    num_v_heads: int,
    head_v_dim: int,
    norm_before_gate: bool,
    activation: str,
    scale: torch.Tensor | None = None,
    group_scale_out: torch.Tensor | None = None,
    *,
    match_fla_tiling: bool = False,
) -> None:
    """Gated RMS norm `out = rms_norm(x) * act(z)` for Qwen GDN.

    Args:
        x: (num_tokens, num_v_heads * head_v_dim), contiguous. May alias out.
        z: (num_tokens, num_v_heads * head_v_dim) gate values, typically a
            strided view into the packed in_proj_qkvz output. Only the last
            dim must be contiguous.
        weight: (head_v_dim,) shared per-head norm weight.
        out: (num_tokens, num_v_heads * head_v_dim), contiguous.
        eps: RMS norm epsilon.
        num_v_heads: number of V heads per TP rank.
        head_v_dim: head_v_dim (per-row norm size).
        norm_before_gate: if True, out = norm(x) * act(z), else
            out = norm(x * act(z)).
        activation: "swish"/"silu" or "sigmoid".
        scale: optional static per-tensor FP8 scale; when given, out is
            float8_e4m3fn and must not alias x.
        group_scale_out: optional dynamic FP8 scales, mutually exclusive with
            scale. Requires 128-wide heads and float8_e4m3fn out. Scales are
            float32 with shape (num_tokens, num_v_heads) and strides
            (1, num_tokens) for nonempty input.
        match_fla_tiling: select the tile size using the number of per-head
            rows that the flattened FLA norm would see.

    """
    assert x.shape == z.shape == out.shape and x.dim() == 2
    assert x.stride(-1) == 1 and z.stride(-1) == 1 and out.stride(-1) == 1
    assert weight.shape == (head_v_dim,) and weight.stride(0) == 1
    assert x.shape[1] == num_v_heads * head_v_dim
    assert scale is None or group_scale_out is None
    num_tokens = x.shape[0]
    quant_mode = "none"
    if scale is not None:
        assert out.dtype == torch.float8_e4m3fn and scale.numel() == 1
        quant_mode = "fp8_static"
    elif group_scale_out is not None:
        assert head_v_dim == 128 and out.dtype == torch.float8_e4m3fn
        assert group_scale_out.dtype == torch.float32
        assert group_scale_out.shape == (num_tokens, num_v_heads)
        assert num_tokens == 0 or group_scale_out.stride() == (1, num_tokens)
        scale = group_scale_out
        quant_mode = "fp8_group128"

    if num_tokens == 0:
        return
    block_n = triton.next_power_of_2(head_v_dim)
    # Different tile shapes can alter BF16 rounding at the same token.
    norm_rows = num_tokens * num_v_heads if match_fla_tiling else num_tokens
    rows_per_block = (
        1 if envs.VLLM_BATCH_INVARIANT else calc_rows_per_block(norm_rows, x.device)
    )
    grid = (triton.cdiv(num_tokens, rows_per_block), num_v_heads)
    _fused_gdn_gated_rms_norm_kernel[grid](
        x,
        z,
        weight,
        out,
        scale if scale is not None else weight,
        x.stride(0),
        z.stride(0),
        out.stride(0),
        num_tokens,
        eps,
        N=head_v_dim,
        BLOCK_N=block_n,
        ROWS_PER_BLOCK=rows_per_block,
        NORM_BEFORE_GATE=norm_before_gate,
        ACTIVATION=activation,
        QUANT_MODE=quant_mode,
        num_warps=min(max(block_n // 256, 1), 8),
    )


def fused_gdn_gated_rms_norm_quant(
    *,
    x: torch.Tensor,
    out: torch.Tensor,
    out_proj: "LinearBase",
    head_v_dim: int,
    num_v_heads: int,
    **kwargs,
) -> torch.Tensor | QuantizedActivation:
    """Quantize the gated norm when the output projection can consume it."""
    key = get_input_quant_key(out_proj)
    scale = group_scale_out = None
    if key == kFp8StaticTensorSym:
        scale = out_proj.input_scale
    elif key == kFp8Dynamic128Sym and head_v_dim == 128:
        group_scale_out = torch.empty(
            (num_v_heads, x.shape[0]), dtype=torch.float32, device=x.device
        ).t()
    else:
        fused_gdn_gated_rms_norm(
            x=x, out=out, head_v_dim=head_v_dim, num_v_heads=num_v_heads, **kwargs
        )
        return out

    q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    fused_gdn_gated_rms_norm(
        x=x,
        out=q,
        head_v_dim=head_v_dim,
        num_v_heads=num_v_heads,
        scale=scale,
        group_scale_out=group_scale_out,
        **kwargs,
    )
    activation_scale = scale if group_scale_out is None else group_scale_out
    assert activation_scale is not None
    return QuantizedActivation(
        data=q,
        scale=activation_scale,
        orig_dtype=x.dtype,
        orig_shape=x.shape,
        quant_key=key,
    )

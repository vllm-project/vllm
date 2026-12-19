# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused sigmoid-gate-multiply Triton kernel: `out = x * sigmoid(gate)`."""

import torch

from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8StaticTensorSym,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

_QUANT = {
    None: "none",
    kFp8StaticTensorSym: "fp8",
    kFp8Dynamic128Sym: "fp8_group128",
}


@triton.jit
def _fused_sigmoid_gate_mul_kernel(
    x_ptr,
    gate_ptr,
    out_ptr,
    scale_ptr,
    hidden,
    x_stride_t,
    gate_stride_t,
    out_stride_t,
    BLOCK: tl.constexpr,
    # "none" | "fp8" | "fp8_group128"
    QUANT: tl.constexpr,
    launch_pdl: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < hidden

    if launch_pdl:
        # PDL: this grid may start before the preceding kernel has finished;
        # wait for it before the first load.
        tl.extra.cuda.gdc_wait()
    x = tl.load(x_ptr + row * x_stride_t + offs, mask=mask, other=0.0)
    g = tl.load(gate_ptr + row * gate_stride_t + offs, mask=mask, other=0.0)
    out = x.to(tl.float32) * tl.sigmoid(g.to(tl.float32))
    if QUANT != "none":
        # Quantize the rounded product, as in the unfused chain.
        out = out.to(x_ptr.dtype.element_ty).to(tl.float32)
    if QUANT == "fp8":
        scale = tl.load(scale_ptr)
        out = tl.clamp(out * tl.math.div_rn(1.0, scale), -448.0, 448.0)
    elif QUANT == "fp8_group128":
        out = out.reshape(BLOCK // 128, 128)
        scale = tl.math.div_rn(tl.maximum(tl.max(tl.abs(out), 1), 1e-10), 448.0)
        groups = tl.program_id(1) * (BLOCK // 128) + tl.arange(0, BLOCK // 128)
        tl.store(
            scale_ptr + groups * tl.num_programs(0) + row,
            scale,
            mask=groups * 128 < hidden,
        )
        out = (out * tl.math.div_rn(1.0, scale[:, None])).reshape(BLOCK)
        out = tl.clamp(out, -448.0, 448.0)
    tl.store(
        out_ptr + row * out_stride_t + offs,
        out.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def fused_sigmoid_gate_mul(
    x: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor | None = None,
    key: QuantKey | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute `x * sigmoid(gate)` in a single Triton kernel.

    Falls back to the eager `x * torch.sigmoid(gate)` sequence unless both
    inputs are same-shape, same-dtype, contiguous 2D CUDA tensors.

    Args:
        x: (num_tokens, hidden) tensor, e.g. attention output.
        gate: (num_tokens, hidden) pre-sigmoid gate.
        scale: static per-tensor FP8 scale, or None for other formats.
        key: static per-tensor FP8, dynamic group-128 FP8, or None.

    Returns:
        Output and scale: None for unquantized output, the supplied scale for
        static FP8, or column-major FP32 group scales for group-128 FP8.

    """
    quant = _QUANT[key]
    assert (scale is not None) == (quant == "fp8")
    if quant == "fp8_group128":
        assert x.ndim == 2 and x.shape[-1] % 128 == 0
    if (
        x.ndim != 2
        or x.shape != gate.shape
        or x.dtype != gate.dtype
        or not x.is_contiguous()
        or not gate.is_contiguous()
        or not x.is_cuda
        # The FP8 output is hardcoded to e4m3fn; ROCm GEMMs take fnuz.
        or (key is not None and not current_platform.is_cuda())
    ):
        if quant == "fp8_group128":
            from vllm.model_executor.layers.quantization.utils.fp8_utils import (
                per_token_group_quant_fp8,
            )

            out, _ = fused_sigmoid_gate_mul(x, gate)
            return per_token_group_quant_fp8(
                out, 128, column_major_scales=True, use_ue8m0=False
            )
        out = x * torch.sigmoid(gate)
        if quant == "none":
            return out, None
        # Strided gate view (num_heads == 1 per TP rank): quantize the eager
        # result, matching the unfused chain.
        from vllm import _custom_ops as ops

        return ops.scaled_fp8_quant(out, scale, group_shape=(-1, -1))

    num_tokens, hidden = x.shape
    out = torch.empty_like(x, dtype=x.dtype if quant == "none" else torch.float8_e4m3fn)
    if quant == "fp8_group128":
        scale = torch.empty(
            (hidden // 128, num_tokens), dtype=torch.float32, device=x.device
        ).t()
    if num_tokens == 0 or hidden == 0:
        return out, scale

    if quant == "fp8_group128":
        block = 128 if num_tokens < 32 else 1024
        num_warps = 4
    elif hidden <= 1024:
        block = triton.next_power_of_2(hidden)
        num_warps = 4
    elif hidden <= 4096:
        block = 1024
        num_warps = 4
    else:
        block = 2048
        num_warps = 8

    grid = (num_tokens, triton.cdiv(hidden, block))
    _fused_sigmoid_gate_mul_kernel[grid](
        x,
        gate,
        out,
        scale if scale is not None else x,
        hidden,
        x.stride(0),
        gate.stride(0),
        out.stride(0),
        BLOCK=block,
        QUANT=quant,
        num_warps=num_warps,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return out, scale

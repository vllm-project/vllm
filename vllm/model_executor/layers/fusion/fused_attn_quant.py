# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Producer side of the QuantizedActivation contract for Attention layers.

Given an Attention module and the downstream linear (typically o_proj) it feeds,
fuse output quantization into the attention epilogue when both the linear
advertises a consumable input quantization key (see quant_activation.py) and
the attention backend supports fusing that key via
`attn.impl.fused_output_quant_supported(key)`. Falls back to plain `attn(...)`
when nothing matches, so a model forward can always call
`maybe_fused_attn_quant` unconditionally.

This is the manual-fusion counterpart to AttnQuantFusionPass: when fusion fires
here, `unified_attention_with_output` already receives `output_scale` (and
`output_block_scale` for NVFP4) and the downstream linear consumes a
`QuantizedActivation` without emitting a standalone quant op, so the compiler
pass cannot fuse the same boundary again.
"""

import math
from collections.abc import Callable

import torch

from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8StaticTensorSym,
    kNvfp4Dynamic,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backend import AttentionType

FP8_DTYPE = current_platform.fp8_dtype()
FP4_DTYPE = torch.uint8


def _attn_quant_common_supported(
    attn: Attention,
    linear: LinearBase,
    orig_dtype: torch.dtype,
) -> bool:
    """Common invariants shared across all fused attention output quant paths."""
    if orig_dtype not in (torch.float16, torch.bfloat16):
        return False
    # RowParallelLinear with input_is_parallel=False calls
    # split_tensor_along_last_dim even when tp_size == 1, which requires a plain
    # tensor rather than a QuantizedActivation.
    if not getattr(linear, "input_is_parallel", True):
        return False
    return getattr(attn, "attn_type", AttentionType.DECODER) not in (
        AttentionType.ENCODER_ONLY,
        AttentionType.ENCODER,
    )


def _attn_fp8_static_supported(
    attn: Attention,
    query: torch.Tensor,
    linear: LinearBase,
    output_shape: torch.Size | None,
    orig_dtype: torch.dtype,
) -> bool:
    """Return whether Attention + static per-tensor FP8 output quant can run."""
    scale = getattr(linear, "input_scale", None)
    return (
        isinstance(scale, torch.Tensor)
        and scale.dtype == torch.float32
        and scale.device == query.device
        and scale.numel() == 1
    )


def _attn_fp8_static(
    attn: Attention,
    query: torch.Tensor,
    key: torch.Tensor | None,
    value: torch.Tensor | None,
    linear: LinearBase,
    output_shape: torch.Size | None,
    orig_dtype: torch.dtype,
) -> QuantizedActivation:
    """Attention + FP8 static per-tensor output quantization."""
    # TODO(mgoin): read the consumer scale via the contract instead of reaching
    # into the kernel-specific input_scale attribute.
    scale = linear.input_scale
    output = attn(
        query,
        key,
        value,
        output_shape=output_shape,
        output_dtype=FP8_DTYPE,
        output_scale=scale,
    )
    return QuantizedActivation(
        data=output,
        scale=scale,
        orig_dtype=orig_dtype,
        orig_shape=output.shape,
        quant_key=kFp8StaticTensorSym,
    )


def _attn_nvfp4_dynamic_supported(
    attn: Attention,
    query: torch.Tensor,
    linear: LinearBase,
    output_shape: torch.Size | None,
    orig_dtype: torch.dtype,
) -> bool:
    """Return whether Attention + dynamic NVFP4 output quant can run."""
    scale = getattr(linear, "input_global_scale_inv", None)
    num_output_heads = getattr(attn, "num_output_heads", attn.num_heads)
    hidden_size = num_output_heads * attn.head_size_v
    if output_shape is not None and output_shape[-1] != hidden_size:
        return False
    return (
        attn.head_size_v % 2 == 0
        and hidden_size > 0
        and hidden_size % 16 == 0
        and isinstance(scale, torch.Tensor)
        and scale.dtype == torch.float32
        and scale.device == query.device
        and scale.numel() == 1
    )


def _attn_nvfp4_dynamic(
    attn: Attention,
    query: torch.Tensor,
    key: torch.Tensor | None,
    value: torch.Tensor | None,
    linear: LinearBase,
    output_shape: torch.Size | None,
    orig_dtype: torch.dtype,
) -> QuantizedActivation:
    """Attention + NVFP4 dynamic block output quantization."""
    num_output_heads = getattr(attn, "num_output_heads", attn.num_heads)
    hidden_size = num_output_heads * attn.head_size_v
    if output_shape is not None:
        num_tokens = math.prod(output_shape[:-1])
        packed_output_shape = torch.Size((*output_shape[:-1], hidden_size // 2))
    else:
        num_tokens = query.shape[0]
        packed_output_shape = torch.Size((num_tokens, hidden_size // 2))

    # Block scale output: swizzled 128x4 tensor-core tile layout of FP8 scales,
    # one per 16-element group, matching scaled_fp4_quant and FlashInfer's
    # FP4Tensor convention.
    rounded_m = round_up(num_tokens, 128)
    rounded_n = round_up(hidden_size // 16, 4)
    block_scale = torch.empty(
        (rounded_m, rounded_n),
        dtype=FP8_DTYPE,
        device=query.device,
    )

    # The attention epilogue folds the global scale into the block scales, and
    # the consumer GEMM's alpha (= input_global_scale * weight_global_scale)
    # divides it back out, so pass the reciprocal like scaled_fp4_quant does.
    input_global_scale_inv = linear.input_global_scale_inv

    output = attn(
        query,
        key,
        value,
        output_shape=packed_output_shape,
        output_dtype=FP4_DTYPE,
        output_scale=input_global_scale_inv,
        output_block_scale=block_scale,
    )
    return QuantizedActivation(
        data=output,
        scale=block_scale,
        orig_dtype=orig_dtype,
        orig_shape=torch.Size((output.shape[0], hidden_size)),
        quant_key=kNvfp4Dynamic,
    )


# Consumer input quantization key -> fused Attention output quant producer.
# Backend hardware/kernel capability is checked per layer via
# `attn.impl.fused_output_quant_supported(quant_key)`.
_FUSED_ATTN_QUANT: dict[QuantKey, Callable[..., QuantizedActivation]] = {
    kFp8StaticTensorSym: _attn_fp8_static,
    kNvfp4Dynamic: _attn_nvfp4_dynamic,
}

# Per-key support predicates preserve the unconditional fallback contract when
# consumer scale tensors or shapes do not satisfy the producer's invariants.
_FUSED_ATTN_QUANT_SUPPORT: dict[
    QuantKey,
    Callable[
        [Attention, torch.Tensor, LinearBase, torch.Size | None, torch.dtype],
        bool,
    ],
] = {
    kFp8StaticTensorSym: _attn_fp8_static_supported,
    kNvfp4Dynamic: _attn_nvfp4_dynamic_supported,
}


def maybe_fused_attn_quant(
    attn: Attention,
    query: torch.Tensor,
    key: torch.Tensor | None,
    value: torch.Tensor | None,
    linear: LinearBase,
    output_shape: torch.Size | None = None,
    output_dtype: torch.dtype | None = None,
) -> "torch.Tensor | QuantizedActivation":
    """Apply `attn`, fusing the downstream linear's input quant when possible.

    Returns a QuantizedActivation when both the consumer linear exposes a
    matching input quantization key and `attn.impl` supports fusing that output
    quantization, else the plain attention output tensor.
    """
    quant_key = get_input_quant_key(linear)
    if quant_key is not None:
        producer = _FUSED_ATTN_QUANT.get(quant_key)
        if producer is not None:
            orig_dtype = output_dtype if output_dtype is not None else query.dtype
            impl = getattr(attn, "impl", None)
            if (
                impl is not None
                and _attn_quant_common_supported(attn, linear, orig_dtype)
                and impl.fused_output_quant_supported(quant_key)
            ):
                support = _FUSED_ATTN_QUANT_SUPPORT.get(quant_key)
                if support is None or support(
                    attn, query, linear, output_shape, orig_dtype
                ):
                    return producer(
                        attn,
                        query,
                        key,
                        value,
                        linear,
                        output_shape,
                        orig_dtype,
                    )
    return attn(
        query,
        key,
        value,
        output_shape=output_shape,
        output_dtype=output_dtype,
    )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reference VecInfer attention with a full-precision recent window.

Tokens older than `window` are quantized with the VecInfer codec. The newest
`window` tokens stay in the model's dtype. This is the ground truth for the
paged kernels.
"""

import torch
import torch.nn.functional as F

from vllm.model_executor.layers.quantization.vecinfer.codec import (
    inverse_transform_keys,
    transform_keys,
    vq_decode,
    vq_encode,
)
from vllm.model_executor.layers.quantization.vecinfer.window import (
    DEFAULT_WINDOW,
    RecentWindow,
)


def quantize_keys(
    keys: torch.Tensor, smooth: torch.Tensor, codebook: torch.Tensor
) -> torch.Tensor:
    """Smooth, rotate, quantize, and map keys back to the model space."""
    transformed = transform_keys(keys, smooth)
    decoded = vq_decode(vq_encode(transformed, codebook), codebook)
    return inverse_transform_keys(decoded, smooth).to(keys.dtype)


def quantize_values(values: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    return vq_decode(vq_encode(values, codebook), codebook).to(values.dtype)


def attention_with_window(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    smooth: torch.Tensor,
    k_codebook: torch.Tensor,
    v_codebook: torch.Tensor,
    window: int = DEFAULT_WINDOW,
) -> torch.Tensor:
    """Causal attention for one sequence.

    Args:
        query: `[num_tokens, num_heads, head_dim]`.
        keys: `[num_tokens, num_kv_heads, head_dim]`.
        values: Same shape as `keys`.
        smooth: `[num_kv_heads, head_dim]` key smoothing factors.
        k_codebook: Key codebook in the transformed space.
        v_codebook: Value codebook.
        window: Newest tokens kept at full precision.

    Returns:
        Attention output with the same shape as `query`.

    """
    num_heads = query.shape[1]
    num_kv_heads = keys.shape[1]
    group = num_heads // num_kv_heads
    tail = RecentWindow(window)
    aged_keys: list[torch.Tensor] = []
    aged_values: list[torch.Tensor] = []
    outputs = []
    scale = query.shape[-1] ** -0.5

    for t in range(query.shape[0]):
        aged = tail.append(keys[t : t + 1], values[t : t + 1])
        if aged is not None:
            aged_keys.append(quantize_keys(aged[0], smooth, k_codebook))
            aged_values.append(quantize_values(aged[1], v_codebook))
        tail_k, tail_v = tail.tensors()
        parts_k = [*aged_keys, tail_k]
        parts_v = [*aged_values, tail_v]
        key = torch.cat(parts_k, dim=0).repeat_interleave(group, dim=1)
        value = torch.cat(parts_v, dim=0).repeat_interleave(group, dim=1)
        # query[t]: [H, D] -> [H, 1, D]; keys: [S, H, D] -> [H, S, D]
        out = F.scaled_dot_product_attention(
            query[t].unsqueeze(1),
            key.transpose(0, 1),
            value.transpose(0, 1),
            scale=scale,
        )
        outputs.append(out.squeeze(1))
    return torch.stack(outputs)

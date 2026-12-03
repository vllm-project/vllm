# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.5 gated QK-norm + RoPE/MRoPE + KV-cache insert as one AITER launch.

Not a custom op since the AMD Qwen3.5 model runs eagerly.
"""

import torch

from vllm._aiter_ops import rocm_aiter_ops
from vllm.v1.attention.backends.rocm_aiter_fa import AiterFlashAttentionBackend


def supports_fused_kv_insert(attn_layer: torch.nn.Module) -> bool:
    """Whether this layer's backend lets the model write its BF16 KV cache.

    ROCM_AITER_FA (and its subclasses) report no bypass support under the
    shuffle layout because other external writers produce the packed layout;
    this insert writes either layout.
    """
    backend = attn_layer.attn_backend
    writes_backend_layout = backend.supports_kv_cache_update_bypass or (
        rocm_aiter_ops.is_shuffle_kv_cache_enabled()
        and issubclass(backend, AiterFlashAttentionBackend)
    )
    return (
        rocm_aiter_ops.is_enabled()
        and rocm_aiter_ops.is_triton_qk_norm_mrope_cache_supported()
        and not backend.forward_includes_kv_cache_update
        and writes_backend_layout
        and attn_layer.impl.dcp_world_size == 1
        and attn_layer.kv_sharing_target_layer_name is None
        and attn_layer.kv_cache_dtype in ("auto", "bfloat16")
    )


def fused_qk_norm_rope_kv_insert(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    rotary_emb: torch.nn.Module,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Norm and rotate q/k, insert K/V; returns (q, pre-sigmoid gate)."""
    mrope_section = getattr(rotary_emb, "mrope_section", None)
    if positions.ndim == 2 and not mrope_section:
        positions = positions[0]
    if rocm_aiter_ops.is_shuffle_kv_cache_enabled():
        # [blocks, 2, block_size, kv_heads * head_dim]: one dense
        # [blocks, block_size, kv_heads, head_dim] buffer per side.
        key_cache, value_cache = kv_cache.unflatten(
            -1, (num_kv_heads, head_dim)
        ).unbind(1)
        kv_cache_layout = "SHUFFLE"
    else:
        # [blocks, kv_heads, block_size, 2 * head_dim]: K/V halves are HND views.
        key_cache, value_cache = kv_cache.split(head_dim, dim=-1)
        kv_cache_layout = "HND"
    return rocm_aiter_ops.qk_norm_rope_gated_kv_insert(
        qkv,
        q_weight,
        k_weight,
        eps,
        positions,
        rotary_emb.cos_sin_cache,
        rotary_emb.rotary_dim,
        rotary_emb.is_neox_style,
        tuple(mrope_section) if mrope_section and positions.ndim == 2 else None,
        getattr(rotary_emb, "mrope_interleaved", False),
        num_heads,
        num_kv_heads,
        head_dim,
        key_cache,
        value_cache,
        slot_mapping,
        kv_cache_layout,
    )

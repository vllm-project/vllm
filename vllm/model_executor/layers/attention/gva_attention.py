# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Grouped Value Attention (GVA) over vLLM's paged KV cache.

GVA caches, per token and layer, G value vectors of d_h numbers and one RoPE key
of d_r numbers shared by all heads. Content keys are never cached: head h's key
is v_g @ key_synth[h], so the model folds key_synth into the query (q_tilde) and
the scores are q_tilde . v_g + q_rope . k_rope.

The cache is one row of G * d_h + d_r numbers per token (the values, then the
RoPE key), stored like MLA's latent cache: one tensor per layer of shape
[num_pages, page_size, G * d_h + d_r]. vLLM allocates the pages, assigns them
to requests and chooses each new token's slot; this layer writes the new rows
and runs the GVA kernels on them.
"""

import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backends.gva_attn import (
    GVAAttentionBackend,
    GVAAttentionMetadata,
)
from vllm.v1.attention.ops.triton_gva_decode import gva_decode_attention
from vllm.v1.attention.ops.triton_gva_prefill import gva_prefill_attention
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheLayerConfig, MLAAttentionSpec


class GVAAttention(nn.Module, AttentionLayerBase):
    def __init__(
        self,
        num_heads: int,
        num_value_groups: int,
        value_head_dim: int,
        rope_head_dim: int,
        scale: float,
        cache_config: CacheConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if cache_config is not None and cache_config.cache_dtype != "auto":
            raise NotImplementedError(
                "GVA attention supports only kv_cache_dtype='auto', got "
                f"{cache_config.cache_dtype!r}."
            )
        self.num_heads = num_heads
        self.num_value_groups = num_value_groups
        self.value_head_dim = value_head_dim
        self.rope_head_dim = rope_head_dim
        self.scale = scale
        self.layer_name = prefix

        vllm_config = get_current_vllm_config()
        self.kv_cache_torch_dtype = vllm_config.model_config.dtype
        static_forward_context = vllm_config.compilation_config.static_forward_context
        if prefix in static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        static_forward_context[prefix] = self

        self.kv_cache = torch.tensor([])  # bound by bind_kv_cache()
        # Scale argument of the cache-write op; unused for an unquantized cache.
        self._kv_scale = torch.ones((), dtype=torch.float32)

    def get_attn_backend(self) -> type[GVAAttentionBackend]:
        return GVAAttentionBackend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        spec = MLAAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            head_size=self.num_value_groups * self.value_head_dim + self.rope_head_dim,
            dtype=self.kv_cache_torch_dtype,
        )
        return FullAttentionManager.layer_config(spec)

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        # [num_pages, 1, page_size, row] -> [num_pages, page_size, row]
        self.kv_cache = kv_cache.squeeze(1)
        self._kv_scale = self._kv_scale.to(kv_cache.device)

    def forward(
        self,
        q_tilde: torch.Tensor,
        q_rope: torch.Tensor,
        v: torch.Tensor,
        k_rope: torch.Tensor,
    ) -> torch.Tensor:
        """The step's new tokens, flattened over requests:
        q_tilde [T, H, d_h] (query with key_synth folded in), q_rope [T, H, d_r]
        (rotated), v [T, G, d_h], k_rope [T, d_r] (rotated).
        Returns the attention output [T, H, d_h]."""
        output = torch.empty(q_tilde.shape, dtype=q_tilde.dtype, device=q_tilde.device)
        torch.ops.vllm.gva_attention(
            q_tilde, q_rope, v, k_rope, output, self.layer_name
        )
        return output

    def forward_impl(
        self,
        q_tilde: torch.Tensor,
        q_rope: torch.Tensor,
        v: torch.Tensor,
        k_rope: torch.Tensor,
        output: torch.Tensor,
        forward_context: ForwardContext,
    ) -> None:
        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:  # profiling run: no KV cache yet
            return
        assert isinstance(attn_metadata, dict)
        meta = attn_metadata[self.layer_name]
        assert isinstance(meta, GVAAttentionMetadata)

        # Write the new tokens' rows to the slots vLLM chose for them.
        ops.concat_and_cache_mla(
            v.flatten(1),
            k_rope,
            self.kv_cache,
            forward_context.slot_mapping[self.layer_name],
            "auto",
            self._kv_scale,
        )

        # Decodes: one query per request against its pages. The kernel picks
        # the number of KV splits.
        num_decode_tokens = meta.num_decode_tokens
        if num_decode_tokens > 0:
            gd = self.num_value_groups * self.value_head_dim
            v_cache = self.kv_cache[..., :gd].unflatten(
                -1, (self.num_value_groups, self.value_head_dim)
            )
            k_rope_cache = self.kv_cache[..., gd:]
            output[:num_decode_tokens] = gva_decode_attention(
                q_tilde[:num_decode_tokens],
                q_rope[:num_decode_tokens],
                v_cache,
                k_rope_cache,
                meta.decode_seq_lens,
                self.scale,
                block_table=meta.decode_block_table,
            )[0]

        # Prompts: each attends to itself (no cached context).
        for start, end in meta.prompt_ranges:
            output[start:end] = gva_prefill_attention(
                q_tilde[None, start:end],
                q_rope[None, start:end],
                v[None, start:end],
                k_rope[None, start:end],
                self.scale,
            )[0]


@eager_break_during_capture
def gva_attention(
    q_tilde: torch.Tensor,
    q_rope: torch.Tensor,
    v: torch.Tensor,
    k_rope: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    forward_context = get_forward_context()
    layer = forward_context.no_compile_layers[layer_name]
    layer.forward_impl(q_tilde, q_rope, v, k_rope, output, forward_context)


direct_register_custom_op(
    op_name="gva_attention",
    op_func=gva_attention,
    mutates_args=["output"],
)

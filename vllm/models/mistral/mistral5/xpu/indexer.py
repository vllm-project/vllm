# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSA lightning indexer and self-addressed FP8 key cache for Mistral 5."""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedConfig

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import LayerNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
from vllm.models.kimi_k3.common.dsa_cache import (
    KimiK3IndexerBackend,
    SelfAddressedMLASpec,
)
from vllm.models.mistral.common.layer_pattern import get_mistral5_layer_specs
from vllm.utils.deep_gemm import is_deep_gemm_supported
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    KVCacheLayerConfig,
    MLAAttentionSpec,
    SparseCacheRole,
)

# DeepGEMM instantiates its MQA-logits kernels only for these indexer head
# counts (`csrc/apis/attention.hpp` asserts num_heads == 32 or 64).
_DEEP_GEMM_MQA_LOGITS_NUM_HEADS = (32, 64)


def _max_prefill_buffer_size(
    vllm_config: VllmConfig, cache_head_dim: int, cache_dtype: torch.dtype
) -> int:
    """Entry capacity of the indexer's flattened-KV prefill workspace.

    Upstream's `get_max_prefill_buffer_size` assumes DeepSeek-V3.2's 132-byte fp8
    index entry; this sizes the same flashmla_sparse latent budget
    (factor * max_model_len latents) in entries of Mistral 5's cache row
    (`cache_head_dim` elements of `cache_dtype`).
    """
    max_model_len = vllm_config.model_config.max_model_len
    factor = vllm_config.attention_config.sparse_mla_prefill_workspace_factor
    assert factor is not None, "sparse_mla_prefill_workspace_factor must be set"
    hf_text_config = vllm_config.model_config.hf_text_config
    if getattr(hf_text_config, "kv_lora_rank", None) is None:
        return max_model_len * (576 * 2 // 132) * factor
    latent_bytes = (hf_text_config.kv_lora_rank + hf_text_config.qk_rope_head_dim) * 2
    entry_bytes = cache_head_dim * cache_dtype.itemsize
    # A single over-budget request is passed through whole, so the workspace has
    # to hold the longest one no matter how tight the ratio gets.
    return max_model_len * max(1, (latent_bytes // entry_bytes) * factor)


def _padded_indexer_num_heads(num_heads: int) -> int:
    """Pad indexer Q head count up to DeepGEMM's supported MQA-logits counts."""
    if not is_deep_gemm_supported():
        return num_heads
    return next(
        (h for h in sorted(_DEEP_GEMM_MQA_LOGITS_NUM_HEADS) if h >= num_heads),
        num_heads,
    )


def indexer_cache_row(config: PreTrainedConfig) -> tuple[int, torch.dtype]:
    """Elements per token of the indexer key cache and their dtype."""
    head_dim = config.index_head_dim
    if getattr(config, "dsa_fp8_indexer", True):
        return head_dim + head_dim // 128 * 4, torch.uint8
    return head_dim, torch.bfloat16


def _draft_row_bytes_per_token(
    vllm_config: VllmConfig, attn_page_size_1_token: int
) -> int:
    """Extra per-token bytes contributed by a SparseMQA+DSA MTP draft model."""
    spec_config = getattr(vllm_config, "speculative_config", None)
    if spec_config is None or spec_config.draft_model_config is None:
        return 0
    draft = spec_config.draft_model_config.hf_config.get_text_config()
    if (
        getattr(draft, "model_type", None) != "mistral5_mtp"
        or getattr(draft, "index_topk", None) is None
    ):
        return 0
    draft_layer_types = getattr(draft, "layer_types", None) or ["full_attention"] * int(
        getattr(draft, "num_hidden_layers", 0)
    )
    draft_attn = sum(lt == "full_attention" for lt in draft_layer_types)
    if not draft_attn:
        return 0
    draft_index_width, draft_index_dtype = indexer_cache_row(draft)
    return draft_attn * (
        attn_page_size_1_token + draft_index_width * draft_index_dtype.itemsize
    )


def packed_hybrid_block_size(
    vllm_config: VllmConfig,
    attn_page_size_1_token: int,
    state_bytes: int,
    alignment: int,
) -> int | None:
    """Block size of a sparse MQA hybrid whose indexers share the attention blocks."""
    config = vllm_config.model_config.hf_text_config
    if getattr(config, "index_topk", None) is None:
        return None
    specs = get_mistral5_layer_specs(config)
    num_states = sum(spec.is_linear_attention for spec in specs)
    num_attn = sum(not spec.is_linear_attention for spec in specs)
    num_indexers = sum(spec.has_indexer for spec in specs)
    if not (num_attn and num_states and num_indexers):
        return None
    index_width, index_dtype = indexer_cache_row(config)
    row_bytes_per_token = (
        num_attn * attn_page_size_1_token
        + num_indexers * index_width * index_dtype.itemsize
        + _draft_row_bytes_per_token(vllm_config, attn_page_size_1_token)
    )
    states_per_row = cdiv(num_states, cdiv(num_states, num_attn))
    block_size = alignment * cdiv(
        states_per_row * state_bytes, alignment * row_bytes_per_token
    )
    user_block_size = alignment * cdiv(vllm_config.cache_config.block_size, alignment)
    return max(block_size, user_block_size)


class MistralIndexerCache(nn.Module, AttentionLayerBase):
    """Self-addressed FP8/BF16 key cache of the Mistral 5 DSA indexer."""

    def __init__(
        self,
        *,
        head_dim: int,
        dtype: torch.dtype,
        prefix: str,
        self_addressed: bool = True,
    ) -> None:
        super().__init__()
        self.self_addressed = self_addressed
        self.kv_cache = torch.tensor([], dtype=dtype)
        self.head_dim = head_dim
        self.dtype = dtype
        self.prefix = prefix
        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate sparse-indexer layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        # [B, H=1, N, C] -> [B, N, C] as expected by the indexer kernels.
        self.kv_cache = kv_cache.squeeze(1)

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        spec = MLAAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=self.head_dim,
            dtype=self.dtype,
            cache_role=SparseCacheRole.INDEXER,
        )
        if self.self_addressed:
            spec = SelfAddressedMLASpec.from_spec(spec)
        return FullAttentionManager.layer_config(spec)

    def forward(self) -> None:
        return None

    def get_attn_backend(self) -> type[AttentionBackend]:
        if self.self_addressed:
            return KimiK3IndexerBackend
        return DeepseekV32IndexerBackend


class Mistral5Indexer(nn.Module):
    """DSA lightning indexer for Mistral 5 (NoPE, no SSMax, 8 heads padded to 32)."""

    quant_block_size = 128

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        topk_indices_buffer: torch.Tensor,
        prefix: str,
    ) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.topk_tokens = config.index_topk
        self.is_fp8 = getattr(config, "dsa_fp8_indexer", True)
        self.n_heads_padded = (
            _padded_indexer_num_heads(self.n_heads) if self.is_fp8 else self.n_heads
        )
        eps = getattr(config, "indexer_norm_eps", 1e-6)

        self.q_input_norm = LayerNorm(hidden_size, eps=eps)
        self.wq_b = ReplicatedLinear(
            hidden_size,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.wq_b",
        )
        self.wk_weights_proj = MergedColumnParallelLinear(
            hidden_size,
            [self.head_dim, self.n_heads],
            bias=False,
            quant_config=None,
            disable_tp=True,
            prefix=f"{prefix}.wk_weights_proj",
        )
        self.k_norm = LayerNorm(self.head_dim, eps=eps)
        self.weights_scale = self.head_dim**-0.5 * self.n_heads**-0.5
        self.topk_indices_buffer = topk_indices_buffer

        cache_head_dim, cache_dtype = indexer_cache_row(config)
        self.k_cache = MistralIndexerCache(
            head_dim=cache_head_dim,
            dtype=cache_dtype,
            prefix=f"{prefix}.k_cache",
            self_addressed=True,
        )
        max_total_seq_len = _max_prefill_buffer_size(
            vllm_config, cache_head_dim, cache_dtype
        )
        self.indexer_op = SparseAttnIndexer(
            self.k_cache,
            self.quant_block_size,
            "ue8m0",
            self.topk_tokens,
            self.head_dim,
            vllm_config.model_config.max_model_len,
            max_total_seq_len,
            topk_indices_buffer,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        q_in = self.q_input_norm(hidden_states)
        q, _ = self.wq_b(q_in)
        q = q.view(-1, self.n_heads, self.head_dim)
        kw, _ = self.wk_weights_proj(hidden_states)
        k, weights = kw.split([self.head_dim, self.n_heads], dim=-1)

        k = self.k_norm(k)
        if self.n_heads_padded != self.n_heads:
            pad_heads = self.n_heads_padded - self.n_heads
            q = F.pad(q, (0, 0, 0, pad_heads))
            weights = F.pad(weights, (0, pad_heads))

        if not self.is_fp8:
            weights = weights * self.weights_scale
            return self.indexer_op(hidden_states, q, k, weights)

        q_fp8, q_scale = per_token_group_quant_fp8(
            q.reshape(-1, self.head_dim),
            self.quant_block_size,
            column_major_scales=False,
            use_ue8m0=True,
        )
        q_fp8 = q_fp8.view(-1, self.n_heads_padded, self.head_dim)
        q_scale = q_scale.view(-1, self.n_heads_padded)
        weights = weights * q_scale * self.weights_scale
        return self.indexer_op(hidden_states, q_fp8, k, weights)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek Sparse Attention (DSA) for the Transformers modeling backend."""

from typing import TYPE_CHECKING, cast

import torch
from torch import nn

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.layers.sparse_attn_indexer import (
    DeepseekV32IndexerCache,
    SparseAttnIndexer,
)
from vllm.models.kimi_k3.common.dsa_cache import (
    KimiK3IndexerCache,
    KimiK3IndexerMetadataBuilder,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backends.mla.index_group import (
    SparseMLAIndexGroupBuilder,
    get_sparse_mla_index_group_max_rows,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerBackend,
    DeepseekV32IndexerMetadata,
    get_max_prefill_buffer_size,
)

if TYPE_CHECKING:
    from transformers import PreTrainedConfig

    from vllm.config import VllmConfig

QUANT_BLOCK_SIZE = 128
"""Group size for quantizing indexer queries and keys to FP8."""


def record_topk_ready(topk_indices_buffer: torch.Tensor, layer_name: str) -> None:
    """Tell the sparse MLA layer `layer_name` that its top-k is in
    `topk_indices_buffer`. An op, because Dynamo cannot replay the CUDA event."""
    layer = get_forward_context().no_compile_layers[layer_name]
    layer.impl.record_logical_topk_ready()


direct_register_custom_op(
    "transformers_record_topk_ready",
    record_topk_ready,
    mutates_args=["topk_indices_buffer"],
    fake_impl=lambda topk_indices_buffer, layer_name: None,
)


@eager_break_during_capture
def append_window(
    topk_indices: torch.Tensor, out: torch.Tensor, k_cache_name: LayerNameType
) -> None:
    """Write each token's row of `topk_indices` to `out`, followed by the keys in the
    token's sliding window. -1 marks an unused slot."""
    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict):
        return  # Memory profiling run
    metadata = attn_metadata[_resolve_layer_name(k_cache_name)]
    positions = cast(DeepseekV32IndexerMetadata, metadata).positions
    assert positions is not None
    num_tokens, topk = len(positions), topk_indices.shape[1]
    distances = torch.arange(out.shape[1] - topk, device=out.device)
    out[:num_tokens, :topk] = topk_indices[:num_tokens]
    window = out[:num_tokens, topk:]
    torch.sub(positions[:, None], distances, out=window).clamp_(min=-1)


direct_register_custom_op(
    "transformers_append_window",
    append_window,
    mutates_args=["out"],
    fake_impl=lambda topk_indices, out, k_cache_name: None,
)


class IndexerBackend(DeepseekV32IndexerBackend):
    @staticmethod
    def get_builder_cls() -> type[KimiK3IndexerMetadataBuilder]:
        return KimiK3IndexerMetadataBuilder


class IndexerCache(KimiK3IndexerCache):
    """Writes its keys at slots from the block table, so a packed KV cache can split a
    larger block, which other layers may need, into the ones the kernels take."""

    def get_attn_backend(self) -> type[IndexerBackend]:
        return IndexerBackend


class TopkBuffers:
    """The top-k buffers a model's DSA layers share. Each indexer overwrites them for
    its own layer and the ones after it."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        config: "PreTrainedConfig",
        selector: nn.Module,
    ):
        if config.index_group_size != 1:
            raise NotImplementedError(
                "DSA indexers that pool their keys are not supported, got "
                f"`index_group_size={config.index_group_size}`."
            )
        # Selectors may keep every key in a window and spend `index_topk` on older ones
        self.window: int = getattr(selector, "sliding_window", None) or 0
        if self.window and (
            vllm_config.parallel_config.decode_context_parallel_size > 1
            # AITER only reads `index_topk` keys per token
            or current_platform.is_rocm()
        ):
            raise NotImplementedError(
                "DSA indexers with a sliding window support neither decode context "
                "parallelism nor ROCm."
            )

        def create_buffer(width: int) -> torch.Tensor:
            return torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                width,
                dtype=torch.int32,
                device=current_platform.device_type,
            )

        self.indexer_output = self.attention_input = create_buffer(config.index_topk)
        if self.window:
            # The top-k kernels only write contiguous rows
            self.attention_input = create_buffer(config.index_topk + self.window)
        self.index_group_builder = SparseMLAIndexGroupBuilder(
            self.attention_input, get_sparse_mla_index_group_max_rows(vllm_config)
        )


class TopkSelector(nn.Module):
    """Replaces a Transformers DSA indexer's `selector`, keeping the indexer keys in the
    paged KV cache and writing the top-k to the buffer the sparse MLA layers read."""

    def __init__(
        self,
        selector: nn.Module,
        vllm_config: "VllmConfig",
        config: "PreTrainedConfig",
        buffers: TopkBuffers,
        prefix: str,
    ):
        super().__init__()
        head_dim = config.index_head_dim
        if head_dim != QUANT_BLOCK_SIZE:
            # The query scale is folded into the per-head weights
            raise NotImplementedError(
                f"DSA indexers need `index_head_dim={QUANT_BLOCK_SIZE}`, "
                f"got {head_dim}."
            )
        self.weights_proj = selector.weights_proj
        self.scaling = selector.softmax_scale * selector.n_heads**-0.5
        self.window = buffers.window
        self.topk_indices_buffer = buffers.attention_input
        # `IndexerCache` needs its KV cache group's slot mapping. PCP splits that over
        # the ranks, and the group that HiSparse gives the keys has none.
        own_slots = (
            vllm_config.parallel_config.prefill_context_parallel_size == 1
            and vllm_config.attention_config.hisparse_config is None
        )
        k_cache = (IndexerCache if own_slots else DeepseekV32IndexerCache)(
            # FP8 keys with one float32 scale per quantization block
            head_dim=head_dim + head_dim // QUANT_BLOCK_SIZE * 4,
            dtype=torch.uint8,
            prefix=f"{prefix}.k_cache",
            cache_config=vllm_config.cache_config,
        )
        k_cache.excluded_window = self.window
        self.sparse_attn_indexer = SparseAttnIndexer(
            k_cache,
            QUANT_BLOCK_SIZE,
            "ue8m0",
            config.index_topk,
            head_dim,
            vllm_config.model_config.max_model_len,
            get_max_prefill_buffer_size(vllm_config),
            buffers.indexer_output,
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        **kwargs,
    ) -> torch.Tensor:
        # [batch=1, num_tokens, ...] -> [num_tokens, ...]
        query, key, hidden_states = (
            x.flatten(0, 1) for x in (query, key, hidden_states)
        )
        weights = self.weights_proj(hidden_states)
        query_fp8, query_scale = per_token_group_quant_fp8(
            query.flatten(0, 1), QUANT_BLOCK_SIZE, use_ue8m0=True
        )
        # Fold the per-head query scale into the head weights
        weights = weights.float() * query_scale.view(weights.shape) * self.scaling
        # Keys are quantized as they are written to the indexer cache, by a kernel
        # that misreads any other dtype than bf16. The first argument only provides
        # the number of tokens and the device.
        topk_indices = self.sparse_attn_indexer(
            key, query_fp8.view(query.shape), key.bfloat16(), weights
        )
        if self.window:
            torch.ops.vllm.transformers_append_window(
                topk_indices,
                self.topk_indices_buffer,
                _encode_layer_name(self.sparse_attn_indexer.k_cache.prefix),
            )
        # The attention layers read the buffer. No rows, because Transformers builds a
        # `[num_tokens, num_tokens]` mask from the ones it gets.
        return topk_indices.new_empty((1, 0, topk_indices.shape[1]))

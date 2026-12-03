# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools
from copy import copy

import numpy as np
import torch

from vllm.config import CacheConfig, VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionType,
    CommonAttentionMetadata,
    subclass_attention_backend,
)
from vllm.v1.attention.selector import get_attn_backend
from vllm.v1.core.single_type_kv_cache_manager import CrossAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    get_kv_quant_mode,
)

logger = init_logger(__name__)


def _get_cross_slot_mapping(
    encoder_seq_lens: np.ndarray,
    block_table_tensor: torch.Tensor,
    kv_cache_spec: AttentionSpec,
    device: torch.device,
) -> torch.Tensor:
    """Get cross-attention slot mappings."""
    block_size = kv_cache_spec.block_size
    slot_mappings = []

    # Find indices with non-zero encoder sequence lengths
    # The majority of parallel requests will be running the
    # decoder, so this list should be relatively small.
    active_indices = np.nonzero(encoder_seq_lens)[0]

    for req_index in active_indices:
        encoder_seq_len = encoder_seq_lens[req_index].item()

        # Calculate the number of blocks needed for this request
        num_blocks_needed = cdiv(encoder_seq_len, block_size)

        # Get the block IDs for this request from the tensor
        req_block_ids = block_table_tensor[req_index]

        # Get only the blocks we need (first num_blocks_needed blocks)
        needed_block_ids = req_block_ids[:num_blocks_needed]

        # All needed blocks are allocated
        i_values = torch.arange(encoder_seq_len, dtype=torch.int64, device=device)
        block_indices = i_values // block_size
        block_offsets = i_values % block_size
        block_numbers = needed_block_ids[block_indices]
        slot_mapping = block_numbers * block_size + block_offsets

        slot_mappings.append(slot_mapping)

    if slot_mappings:
        return torch.cat(slot_mappings)
    else:
        return torch.empty(0, dtype=torch.int64, device=device)


@functools.lru_cache
def create_cross_attention_backend(
    underlying_attn_backend: type[AttentionBackend],
) -> type[AttentionBackend]:
    def prepare(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        for_cudagraph_capture: bool = False,
        **kwargs,
    ) -> None:
        cm = copy(common_attn_metadata)
        cm.causal = False
        assert cm.encoder_seq_lens_cpu is not None
        cm.max_seq_len = int(cm.encoder_seq_lens_cpu.max())
        # Any computed tokens indicates decode step>1 (no chunked prefill).
        # The upper bound is exact for this `> 0` test - prefill rows have
        # num_computed == 0 and decode rows have num_computed > 0.
        query_lens_cpu = cm.query_start_loc_cpu[1:] - cm.query_start_loc_cpu[:-1]
        assert cm.seq_lens_cpu_upper_bound is not None
        num_computed_tokens_cpu = (cm.seq_lens_cpu_upper_bound - query_lens_cpu).numpy()
        # The cross-attention KV cache is written on the first decoder step only.
        encoder_seq_lens_cpu = np.where(
            num_computed_tokens_cpu > 0, 0, cm.encoder_seq_lens_cpu
        )
        cm.seq_lens = common_attn_metadata.encoder_seq_lens
        cm.seq_lens_cpu_upper_bound = torch.from_numpy(
            common_attn_metadata.encoder_seq_lens_cpu
        )
        underlying_attn_backend.prepare(self, cm, for_cudagraph_capture, **kwargs)
        self.forward_context_entry.slot_mapping = _get_cross_slot_mapping(
            encoder_seq_lens_cpu, cm.block_table_tensor, self.kv_cache_spec, self.device
        )

    def write_kv_cache(impl, layer, key, value, slot_mapping) -> None:
        if (
            not underlying_attn_backend.forward_includes_kv_cache_update
            and layer.kv_sharing_target_layer_name is None
            and key is not None
            and value is not None
        ):
            impl.do_kv_cache_update(layer, key, value, layer.kv_cache, slot_mapping)

    def forward(self, layer, impl, query, key, value, output, *args) -> None:
        write_kv_cache(impl, layer, key, value, self.slot_mapping)
        underlying_attn_backend.forward(
            self, layer, impl, query, key, value, output, *args
        )

    underlying_impl = underlying_attn_backend.get_impl_cls()

    class CrossAttentionImpl(underlying_impl):  # type: ignore[valid-type,misc]
        """Deprecated: the legacy path for an underlying backend that
        dispatches through its metadata."""

        def forward(self, layer, query, key, value, kv_cache, attn_metadata, *args):
            if attn_metadata is not None:
                write_kv_cache(self, layer, key, value, attn_metadata.slot_mapping)
            return super().forward(
                layer, query, key, value, kv_cache, attn_metadata, *args
            )

    return subclass_attention_backend(
        "CrossAttention_",
        underlying_attn_backend,
        {
            "prepare": prepare,
            "forward": forward,
            "get_impl_cls": staticmethod(lambda: CrossAttentionImpl),
            "forward_includes_kv_cache_update": True,
        },
    )


class CrossAttention(Attention):
    """Cross-attention for encoder-decoder models.
    Handles attention between decoder queries and encoder keys/values.
    """

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        cache_config: CacheConfig | None = None,
        attn_type: str | None = None,
        **kwargs,
    ):
        dtype = torch.get_default_dtype()

        if cache_config is not None:
            kv_cache_dtype = cache_config.cache_dtype
        else:
            kv_cache_dtype = "auto"

        if attn_type is not None:
            assert attn_type == AttentionType.ENCODER_DECODER, (
                "CrossAttention only supports AttentionType.ENCODER_DECODER"
            )

        underlying_attn_backend = get_attn_backend(
            head_size,
            dtype,
            kv_cache_dtype,
            attn_type=AttentionType.ENCODER_DECODER,
        )
        attn_backend = create_cross_attention_backend(underlying_attn_backend)

        super().__init__(
            num_heads=num_heads,
            head_size=head_size,
            scale=scale,
            cache_config=cache_config,
            attn_backend=attn_backend,
            attn_type=AttentionType.ENCODER_DECODER,
            **kwargs,
        )

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        spec = AttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_size,
            dtype=self.kv_cache_torch_dtype,
            kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),
        )
        return CrossAttentionManager.layer_config(spec)

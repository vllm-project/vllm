# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace

import numpy as np
import torch

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.model_executor.models.extract_hidden_states import (
    CacheOnlyAttentionImpl,
    CacheOnlyAttentionLayer,
)
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheLayerConfig, MLAAttentionSpec


class MRoPEPositionCache(CacheOnlyAttentionLayer):
    """Caches the M-RoPE positions of every token next to its KV.

    Pruned media (EVS) gets content-dependent positions, which cannot be rebuilt
    from the token ids. Storing them as one more (replicated, single-head) KV
    cache layer puts them in the same blocks as the rest of the request's KV, so
    the KV cache manager, the prefix cache and KV connectors carry them along. A
    request that reuses cached blocks, from the prefix cache or loaded from a
    prefill instance, reads them back instead of running the encoder.

    NOTE: Only P/D needs this to avoid recomputing the media on D. If P sent its
    final hidden state along with the KV, D would sample the first token without
    running the prompt tail, so it would need just the per-request M-RoPE delta
    for decode, not the per-token positions. The local prefix cache would still
    need them.
    """

    def __init__(self, num_dims: int, prefix: str):
        vllm_config = get_current_vllm_config()
        # Positions are exact, never quantized.
        cache_config = replace(vllm_config.cache_config, cache_dtype="auto")
        super().__init__(
            num_heads=1, head_size=num_dims, cache_config=cache_config, prefix=prefix
        )
        self.num_dims = num_dims
        self.kv_cache_torch_dtype = torch.int32
        self.impl = CacheOnlyAttentionImpl(1, num_dims, "auto", torch.int32)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """Store `positions` ([num_dims, num_tokens]) at their tokens' slots."""
        return super().forward(positions.t().to(torch.int32).unsqueeze(1))

    def load(
        self, block_ids: list[int], block_size: int, num_tokens: int
    ) -> np.ndarray:
        """Positions ([num_dims, num_tokens]) of a request's first tokens."""
        tokens = np.arange(num_tokens)
        blocks = np.asarray(block_ids, dtype=np.int64)[tokens // block_size]
        slots = torch.from_numpy(blocks * block_size + tokens % block_size)
        slots = slots.to(self.kv_cache.device)
        # The cache is bound as [num_kernel_blocks, 1, kernel_block_size, C].
        kernel_block_size = self.kv_cache.shape[2]
        positions = self.kv_cache[
            slots // kernel_block_size, 0, slots % kernel_block_size
        ]
        with gpu_sync_allowed():
            return positions.t().contiguous().cpu().numpy()

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        # Managed like the model's full attention layers, so it groups with them
        # and shares their block ids; one head, replicated across TP ranks.
        spec = MLAAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=self.num_dims,
            dtype=torch.int32,
        )
        return FullAttentionManager.layer_config(spec)

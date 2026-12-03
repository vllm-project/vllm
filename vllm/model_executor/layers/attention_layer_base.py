# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Base class for attention-like layers."""

from abc import ABC, abstractmethod

import torch

from vllm.config import VllmConfig
from vllm.v1.attention.backend import AttentionBackend, AttentionImpl
from vllm.v1.kv_cache_interface import KVCacheLayerConfig


class AttentionLayerBase(ABC):
    """Base class for attention-like layers (Attention, Mamba, etc.)
    that support the v1 engine.

    This provides a common interface for getting attention backends
    from different layer types.
    """

    impl: "AttentionImpl"
    supports_dcp: bool = True
    # Set by the speculator on its draft model's layers.
    is_draft_layer: bool = False
    # Name of the layer whose KV cache this layer reads instead of owning one.
    kv_sharing_target_layer_name: str | None = None

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        """Bind the selected backend's runtime view of the allocated cache."""
        self.kv_cache = self.get_attn_backend().get_runtime_views(kv_cache, self)

    @abstractmethod
    def get_attn_backend(self) -> type[AttentionBackend]:
        """Get the attention backend class for this layer."""
        pass

    @abstractmethod
    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig | None:
        """Get the KV cache config for this layer.
        May be None if the layer does not need KV cache.
        """
        pass

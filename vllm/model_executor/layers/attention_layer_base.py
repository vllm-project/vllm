# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Base class for attention-like layers."""

from abc import ABC, abstractmethod
from typing import Generic

import torch
from typing_extensions import TypeVar

from vllm.config import VllmConfig
from vllm.config.parallel import ParallelGroup
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionImplBase,
)
from vllm.v1.kv_cache_interface import KVCacheLayerConfig

_ImplT = TypeVar("_ImplT", bound=AttentionImplBase, default=AttentionImpl)


class AttentionLayerBase(ABC, Generic[_ImplT]):
    """Base class for attention-like layers (Attention, Mamba, etc.)
    that support the v1 engine.

    This provides a common interface for getting attention backends
    from different layer types.
    """

    impl: _ImplT
    supports_dcp: bool = True
    # The parallelism group whose sizes this layer runs at, if not the model's.
    parallel_group: ParallelGroup | None = None
    # Set by the speculator on its draft model's layers.
    is_draft_layer: bool = False
    # Name of the layer whose KV cache this layer reads instead of owning one.
    kv_sharing_target_layer_name: str | None = None

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        """Bind the allocated KV cache tensor to this layer.

        The default stores the cache view as-is; subclasses (e.g. Mamba)
        override this to unpack the raw buffer into per-state views.
        """
        self.kv_cache = kv_cache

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

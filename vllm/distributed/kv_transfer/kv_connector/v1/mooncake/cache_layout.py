# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-layer KV cache layout hooks for Mooncake transfer registration.

The connector turns one layer's KV cache into the tensors whose storages it
pins. Some caches expose a single packed tensor per layer, others keep the
components in separate tensors. A platform returns a layout implementation and
the connector walks whatever tensors it yields.
"""

from collections.abc import Iterable
from typing import Any, Protocol

import torch

from vllm.platforms import current_platform


class LayerCacheLayout(Protocol):
    """Maps one layer's KV cache to the tensors registered for transfer."""

    def iter_layer_tensors(self, layer_name: str, cache: Any) -> Iterable[torch.Tensor]:
        """Yields the tensors that make up one layer's cache."""

    def block_length(self, layer_spec: Any, tensor: torch.Tensor) -> int | None:
        """Bytes of one physical block in ``tensor``.

        Returning ``None`` keeps the connector's spec-driven length rule.
        """


class PackedLayerCacheLayout:
    """Caches that carry one packed tensor per layer."""

    def iter_layer_tensors(self, layer_name: str, cache: Any) -> Iterable[torch.Tensor]:
        return (cache,)

    def block_length(self, layer_spec: Any, tensor: torch.Tensor) -> int | None:
        return None


class SeparateLayerCacheLayout:
    """Caches that keep the components in separate tensors."""

    def iter_layer_tensors(self, layer_name: str, cache: Any) -> Iterable[torch.Tensor]:
        if isinstance(cache, (tuple, list)):
            return tuple(cache)
        return (cache,)

    def block_length(self, layer_spec: Any, tensor: torch.Tensor) -> int | None:
        # A component can share a page with siblings and start at a non-zero
        # offset, so its block stride is the page, not its payload.
        if tensor.ndim < 2 or tensor.shape[0] == 0:
            return None
        return tensor.numel() // tensor.shape[0] * tensor.element_size()


def get_layer_cache_layout() -> LayerCacheLayout:
    """Picks the layout for the active platform."""
    hook = getattr(current_platform, "get_layer_cache_layout", None)
    if callable(hook):
        return hook()
    return PackedLayerCacheLayout()

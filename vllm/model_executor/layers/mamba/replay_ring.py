# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request-local ReplaySSM rings backed by the shared block pool."""

from collections.abc import Mapping
from math import prod

import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import (
    ComponentSpec,
    KVCacheLayerConfig,
    ReplayPageSpec,
    ReplayRingSpec,
)


class _RingMetadataBuilder(AttentionMetadataBuilder[torch.Tensor]):
    _cudagraph_support = AttentionCGSupport.ALWAYS

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> torch.Tensor:
        table = common_attn_metadata.block_table_tensor
        assert table.shape[1] == 1
        return table[:, 0]


class _RingBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "REPLAY_RING"

    @staticmethod
    def get_builder_cls() -> type[_RingMetadataBuilder]:
        return _RingMetadataBuilder

    @classmethod
    def is_ssm(cls) -> bool:
        return True

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return True


class ReplayRingBuffer(AttentionLayerBase):
    """Register replay storage and bind views of the shared pool.

    CircularBufferManager allocates and releases the physical blocks.
    """

    indices: torch.Tensor
    page_spec: ReplayPageSpec | None = None
    siblings: tuple["ReplayRingBuffer", ...] = ()

    def __init__(
        self,
        config: VllmConfig,
        prefix: str,
        components: str,
        shapes: tuple[tuple[int, ...], ...],
        dtypes: tuple[torch.dtype, ...],
    ) -> None:
        self.shapes = shapes
        self.dtypes = dtypes
        # A single logical state keeps the scheduler LCM independent of the
        # physical ring length (including speculative rows).
        self.spec = ReplayRingSpec(
            block_size=1,
            component_specs=tuple(
                (
                    name,
                    ComponentSpec(
                        block_size=1,
                        num_heads=shape[0],
                        state_content_bytes=prod(shape[1:]) * dtype.itemsize,
                    ),
                )
                for name, shape, dtype in zip(
                    components, self.shapes, self.dtypes, strict=True
                )
            ),
        )
        self.prefix = f"{prefix}.replay_ring"
        context = config.compilation_config.static_forward_context
        if self.prefix in context:
            raise ValueError(f"Duplicate layer name: {self.prefix}")
        context[self.prefix] = self

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        return CircularBufferManager.layer_config(self.spec)

    def get_attn_backend(self) -> type[AttentionBackend]:
        return _RingBackend

    def bind_page(
        self, spec: ReplayPageSpec, context: Mapping[str, "ReplayRingBuffer"]
    ) -> None:
        leader, *others = spec.components
        assert leader == self.prefix
        self.page_spec = spec
        self.siblings = tuple(context[n] for n in others)
        self.bind_kv_cache(self.page)

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        self.page = kv_cache
        if self.page_spec is None:
            self._bind_components(kv_cache)
            return
        for ring, view in zip(
            (self, *self.siblings), self.page_spec.split(kv_cache).values(), strict=True
        ):
            ring._bind_components(view)

    def _bind_components(self, kv_cache: torch.Tensor) -> None:
        self.kv_cache = tuple(
            view.view(dtype).view(len(view), *shape)
            for view, dtype, shape in zip(
                self.spec.split(kv_cache).values(),
                self.dtypes,
                self.shapes,
                strict=True,
            )
        )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request-local ReplaySSM rings backed by the shared block pool."""

from math import prod

import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import (
    ComponentSpec,
    KVCacheGroup,
    KVCacheLayerConfig,
    MultiComponentSpec,
)


class ReplayRingSpec(MultiComponentSpec):
    @property
    def component_alignment(self) -> int:
        return 16


class ReplayRingGrouping:
    """Keep the target groups intact and fit private rings in their block width."""

    @classmethod
    def get_kv_cache_groups(
        cls,
        vllm_config: VllmConfig,
        layer_configs: dict[str, KVCacheLayerConfig],
    ) -> list[KVCacheGroup]:
        from vllm.v1.core.kv_cache_planning import (
            _get_kv_cache_bytes_per_block,
            get_kv_cache_groups,
            pack_layers,
        )

        rings = {
            n: lc
            for n, lc in layer_configs.items()
            if isinstance(lc.spec, ReplayRingSpec)
        }
        if not rings:
            return get_kv_cache_groups(vllm_config, layer_configs)
        target = {n: lc for n, lc in layer_configs.items() if n not in rings}
        groups = get_kv_cache_groups(vllm_config, target)
        layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
        width = _get_kv_cache_bytes_per_block(groups, layout)
        page_size = width
        if not layout.is_block_outermost:
            sizes = {
                s.page_size_bytes for g in groups for s in g.kv_cache_specs.values()
            }
            if len(sizes) != 1:
                raise ValueError("Packing replay rings requires uniform target pages")
            page_size = sizes.pop()
        if not layout.is_block_compact or page_size % 16:
            raise ValueError("Replay rings require compact, 16-byte aligned pages")

        pages = pack_layers({n: lc.spec for n, lc in rings.items()}, page_size)
        per_group = width // page_size
        for start in range(0, len(pages), per_group):
            batch = pages[start : start + per_group]
            groups.append(
                KVCacheGroup.from_layers(
                    {n: rings[n] for page in batch for n in page},
                    enable_kv_transfer=False,
                    packed_page_size=None if layout.is_block_outermost else page_size,
                )
            )
        return groups


class _RingBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "REPLAY_RING"

    @staticmethod
    def get_builder_cls() -> None:
        return None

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

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        self.kv_cache = tuple(
            view.view(dtype).view(len(view), *shape)
            for view, dtype, shape in zip(
                self.spec.split(kv_cache).values(),
                self.dtypes,
                self.shapes,
                strict=True,
            )
        )

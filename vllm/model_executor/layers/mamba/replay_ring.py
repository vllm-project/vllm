# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request-local ReplaySSM rings backed by the shared block pool."""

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
    KVCacheGroup,
    KVCacheLayerConfig,
    MultiComponentSpec,
)


def plan_replay_groups(
    vllm_config: VllmConfig, layer_configs: dict[str, KVCacheLayerConfig]
) -> list[KVCacheGroup]:
    from vllm.v1.core.kv_cache_planning import (
        _get_kv_cache_bytes_per_block,
        get_kv_cache_groups,
    )
    from vllm.v1.kv_cache_layout import KVCacheLayout

    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    if layout not in (KVCacheLayout.BLNHC, KVCacheLayout.BLHNC):
        raise ValueError(f"ReplaySSM rings require block-major layout, got {layout}")
    rings = {
        n: lc for n, lc in layer_configs.items() if isinstance(lc.spec, ReplayRingSpec)
    }
    original = {n: lc for n, lc in layer_configs.items() if n not in rings}
    groups = get_kv_cache_groups(vllm_config, original)
    width = _get_kv_cache_bytes_per_block(groups, layout)
    append_replay_groups(groups, rings, width)
    assert _get_kv_cache_bytes_per_block(groups, layout) == width
    return groups


def append_replay_groups(
    groups: list[KVCacheGroup], rings: dict[str, KVCacheLayerConfig], block_bytes: int
) -> None:
    """Pack whole layers into the existing physical block width."""
    if block_bytes % 16:
        raise ValueError(f"ReplaySSM needs a 16-byte aligned block, got {block_bytes}")
    batch: dict[str, KVCacheLayerConfig] = {}
    used = 0
    for name, config in rings.items():
        size = config.spec.page_size_bytes
        if size > block_bytes:
            raise ValueError(
                f"{name} requires {size} bytes, available {block_bytes} bytes"
            )
        if used + size > block_bytes:
            groups.append(KVCacheGroup.from_layers(batch, enable_kv_transfer=False))
            batch, used = {}, 0
        batch[name] = config
        used += size
    if batch:
        groups.append(KVCacheGroup.from_layers(batch, enable_kv_transfer=False))


class ReplayRingSpec(MultiComponentSpec):
    @property
    def component_alignment(self) -> int:
        return 16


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


class ReplayRing(AttentionLayerBase):
    indices: torch.Tensor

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

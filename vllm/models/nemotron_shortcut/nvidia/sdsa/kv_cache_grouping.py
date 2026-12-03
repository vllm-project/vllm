# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SDSA's KV cache grouping requirement.

An SDSA layer has two caches: its core's K/V cache (`<layer>.core`) and its
indexer's key cache (`<layer>.indexer.cache`). The indexer selects keys by
position and maps them to core cache slots through its own block table, so the
two must share one KV cache group (one block table, one block size). A model
with SDSA layers inherits SdsaKVCacheGrouping, which adds each indexer cache to
its core's group.
"""

from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import SupportsKVCacheGrouping
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheGroup,
    KVCacheLayerConfig,
    MambaSpec,
)

# Suffixes of an SDSA layer's cache names (SdsaAttention's prefix + suffix).
SDSA_CORE_SUFFIX = ".core"
SDSA_INDEXER_SUFFIX = ".indexer"
SDSA_INDEXER_CACHE_SUFFIX = f"{SDSA_INDEXER_SUFFIX}.cache"


class SdsaKVCacheGrouping(SupportsKVCacheGrouping):
    """vLLM's default KV cache grouping, with each SDSA indexer cache in its
    core's group."""

    @classmethod
    def get_kv_cache_groups(
        cls,
        vllm_config: VllmConfig,
        layer_configs: dict[str, KVCacheLayerConfig],
    ) -> list[KVCacheGroup]:
        from vllm.v1.core.kv_cache_planning import get_kv_cache_groups

        layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
        if layout.is_block_outermost:
            # A block-outer row packs a group's pages side by side, so the
            # indexers group with their cores by default and size the row with
            # them.
            return get_kv_cache_groups(vllm_config, layer_configs)

        others = {
            name: config
            for name, config in layer_configs.items()
            if not name.endswith(SDSA_INDEXER_CACHE_SUFFIX)
        }
        _check_layer_compact_pages(others)
        groups = get_kv_cache_groups(vllm_config, others)
        for group in groups:
            indexers = [
                name.removesuffix(SDSA_CORE_SUFFIX) + SDSA_INDEXER_CACHE_SUFFIX
                for name in group.layer_names
                if name.endswith(SDSA_CORE_SUFFIX)
            ]
            # After the cores, so that the cores keep the regions that they
            # share with the layers of the other groups.
            for name in indexers:
                config = layer_configs[name]
                assert (
                    config.manager_config == group.manager_config
                    and config.spec.block_size == group.block_size
                    and config.spec.dcp_sharded == group.dcp_sharded
                ), f"{name} cannot share its core's block table"
                group.kv_cache_specs[name] = config.spec
        return groups


def _check_layer_compact_pages(layer_configs: dict[str, KVCacheLayerConfig]) -> None:
    """A layer-compact layout overlays each GDP state on one core page, so the
    platform sizes the block for a core page to hold a GDP state. A GDP state
    larger than every attention page means the block was sized for block-outer
    rows instead (`block_outer_kv_supported` predicted the wrong layout). Other
    page differences, such as an MTP head's KV dtype, are padded as usual."""

    def largest(spec_type: type) -> int:
        return max(
            (
                config.spec.page_size_bytes
                for config in layer_configs.values()
                if isinstance(config.spec, spec_type)
            ),
            default=0,
        )

    attention, state = largest(AttentionSpec), largest(MambaSpec)
    if attention and state > attention:
        raise ValueError(
            "The KV cache layout is layer-compact, but the block was sized for "
            f"block-outer rows (a {state} B GDP state exceeds every core page)."
        )

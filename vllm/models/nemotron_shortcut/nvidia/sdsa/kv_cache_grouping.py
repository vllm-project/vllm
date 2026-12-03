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
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig

# Suffixes of an SDSA layer's cache names (SdsaAttention's prefix + suffix).
SDSA_CORE_SUFFIX = ".core"
SDSA_INDEXER_SUFFIX = ".indexer"
SDSA_INDEXER_CACHE_SUFFIX = f"{SDSA_INDEXER_SUFFIX}.cache"

# `layer_types` of the model's config: the layers with SDSA attention and those
# with a GDP recurrent state.
SDSA_LAYER_TYPES = ("full_attention", "shortcut_moe_attn")
GDP_LAYER_TYPES = ("linear_attention", "shortcut_moe_gdp")


class SdsaKVCacheGrouping(SupportsKVCacheGrouping):
    """vLLM's default KV cache grouping, with each SDSA indexer cache in its
    core's group.

    With HiSparse the core's K/V live in HiSparse's host, resident and hot
    caches, and the indexer is a GPU group of its own, so HiSparse does the
    grouping."""

    kv_cache_grouping_defers_to_hisparse = True

    @classmethod
    def get_packed_hybrid_block_size(
        cls,
        vllm_config: VllmConfig,
        attn_page_size_1_token: int,
        mamba_page_size: int,
        alignment: int,
    ) -> int | None:
        """The block size under HiSparse, else None.

        HiSparse packs every layer's page into one block row, so no state page
        is padded to the attention page. A row holds all the SDSA layers' core
        pages, and a state group holds as many GDP layers as there are SDSA
        layers (the default hybrid grouping; fewer with NVFP4 K/V, see
        get_state_group_layers), so size the core row to fit one state group.
        """
        if vllm_config.attention_config.hisparse_config is None:
            return None
        layer_types = vllm_config.model_config.hf_text_config.layer_types
        num_sdsa = sum(t in SDSA_LAYER_TYPES for t in layer_types)
        num_gdp = sum(t in GDP_LAYER_TYPES for t in layer_types)
        if not num_sdsa or not num_gdp:
            return None
        from vllm.v1.hisparse.layout import get_state_group_layers

        target = get_state_group_layers(vllm_config, num_sdsa)
        states_per_row = cdiv(num_gdp, cdiv(num_gdp, target))
        return alignment * cdiv(
            states_per_row * mamba_page_size,
            alignment * num_sdsa * attn_page_size_1_token,
        )

    @classmethod
    def get_kv_cache_groups(
        cls,
        vllm_config: VllmConfig,
        layer_configs: dict[str, KVCacheLayerConfig],
    ) -> list[KVCacheGroup]:
        from vllm.v1.core.kv_cache_planning import get_kv_cache_groups

        others = {
            name: config
            for name, config in layer_configs.items()
            if not name.endswith(SDSA_INDEXER_CACHE_SUFFIX)
        }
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

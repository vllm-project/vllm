# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SDSA caches of Nemotron Shortcut. Its KV cache is block-outer (`BLHNC`):
each block is one row holding every SDSA layer's core page, then every indexer
page, or a GDP group's states at their own size."""

from dataclasses import dataclass, fields
from typing import Self

from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    MLAAttentionSpec,
    get_kv_quant_mode,
)

# Suffixes of an SDSA layer's cache names (SdsaAttention's prefix + suffix).
SDSA_CORE_SUFFIX = ".core"
SDSA_INDEXER_SUFFIX = ".indexer"
SDSA_INDEXER_CACHE_SUFFIX = f"{SDSA_INDEXER_SUFFIX}.cache"
# Layer types (`layer_types` in the text config) by the cache they hold.
SDSA_LAYER_TYPES = ("full_attention", "shortcut_moe_attn")
GDP_LAYER_TYPES = ("linear_attention", "shortcut_moe_gdp")


class SelfAddressed:
    """A cache whose metadata builder computes its slots, in 64-token kernel
    pages: vLLM computes none."""

    @property
    def uses_slot_mapping(self) -> bool:
        return False

    @classmethod
    def from_spec(cls, spec: AttentionSpec) -> Self:
        return cls(**{f.name: getattr(spec, f.name) for f in fields(spec) if f.init})


@dataclass(frozen=True, kw_only=True)
class SdsaCoreSpec(SelfAddressed, AttentionSpec):
    """The SDSA core's K/V cache."""


@dataclass(frozen=True, kw_only=True)
class SdsaIndexerSpec(SelfAddressed, MLAAttentionSpec):
    """The SDSA indexer's key cache."""


def num_mtp_sdsa_layers(vllm_config: VllmConfig) -> int:
    """SDSA layers of an MTP head, which share the target's KV cache group."""
    spec_config = vllm_config.speculative_config
    draft = spec_config.draft_model_config if spec_config is not None else None
    if draft is None or draft.hf_config.model_type != "nemotron_shortcut_mtp":
        return 0
    config = draft.hf_text_config
    repeated = getattr(config, "mtp_use_repeated_layer", False)
    return 1 if repeated else getattr(config, "num_nextn_predict_layers", 1)


def num_sdsa_and_gdp_layers(vllm_config: VllmConfig) -> tuple[int, int]:
    """The whole model's SDSA (with an MTP head's) and GDP layer counts."""
    config = vllm_config.model_config.hf_text_config
    layer_types = getattr(config, "layer_types", None) or ()
    num_gdp = sum(t in GDP_LAYER_TYPES for t in layer_types)
    if getattr(config, "index_topk", None) is None:  # no SDSA
        return 0, num_gdp
    num_sdsa = sum(t in SDSA_LAYER_TYPES for t in layer_types)
    return num_sdsa + num_mtp_sdsa_layers(vllm_config), num_gdp


def sdsa_core_cache_dtypes(vllm_config: VllmConfig) -> tuple[str, ...]:
    """The SDSA cores' KV cache dtypes: the target's, then an MTP head's own."""
    target = vllm_config.cache_config.cache_dtype
    spec_config = vllm_config.speculative_config
    draft = spec_config.kv_cache_dtype if spec_config is not None else None
    if draft is None or draft == target or not num_mtp_sdsa_layers(vllm_config):
        return (target,)
    return (target, draft)


# Layers per HiSparse state group with NVFP4 K/V. The core page is small there (288 B
# per token and layer against 512 B for FP8), so the packed block is set by the state
# page and grows with the group size: 10-layer groups give a 1152-token block,
# 6-layer groups 704, near the FP8 block of 640.
NVFP4_STATE_GROUP_LAYERS = 6


def hisparse_state_group_layers(vllm_config: VllmConfig, num_sparse_layers: int) -> int:
    """The target layers per state group under HiSparse (the model's
    `get_hisparse_state_group_layers`): the number of SDSA layers, as the default
    hybrid grouping does, or fewer with NVFP4 K/V."""
    if vllm_config.cache_config.cache_dtype == "nvfp4":
        return min(NVFP4_STATE_GROUP_LAYERS, num_sparse_layers)
    return num_sparse_layers


def packed_sdsa_block_size(
    vllm_config: VllmConfig,
    core_bytes_per_token: int,
    state_bytes: int,
    alignment: int,
) -> int | None:
    """`get_packed_hybrid_block_size`: the smallest multiple of `alignment`
    whose SDSA row holds a GDP group's states, or None without both SDSA and
    GDP layers.

    A row holds `cdiv(num_gdp, cdiv(num_gdp, num_sdsa))` states of this TP
    rank's size. An MTP head's core may have its own KV cache dtype, and each
    built indexer counts at its own format.
    """
    from vllm.config.vllm import get_layers_from_vllm_config
    from vllm.models.nemotron_shortcut.nvidia.sdsa.attention import SdsaIndexerCache
    from vllm.models.nemotron_shortcut.nvidia.sdsa.backend import (
        SdsaAttentionBackend,
    )
    from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import INDEXER_FORMATS

    num_sdsa, num_gdp = num_sdsa_and_gdp_layers(vllm_config)
    if not (num_sdsa and num_gdp):
        return None
    if vllm_config.attention_config.hisparse_config is not None:
        # HiSparse packs every layer's core page into one block row and keeps the
        # indexer in a GPU group of its own, so the row holds only the cores and the
        # states of the largest state group HiSparse plans.
        from vllm.v1.hisparse.layout import plan_state_groups

        target = hisparse_state_group_layers(vllm_config, num_sdsa)
        states = max(plan_state_groups(target, num_gdp)) * state_bytes
        return alignment * cdiv(states, alignment * num_sdsa * core_bytes_per_token)
    model_config = vllm_config.model_config
    num_mtp = num_mtp_sdsa_layers(vllm_config)
    mtp_core = core_bytes_per_token
    if len(dtypes := sdsa_core_cache_dtypes(vllm_config)) > 1:
        spec = AttentionSpec(
            block_size=1,
            num_kv_heads=model_config.get_num_kv_heads(vllm_config.parallel_config),
            head_size=model_config.get_head_size(),
            dtype=STR_DTYPE_TO_TORCH_DTYPE.get(dtypes[1], model_config.dtype),
            kv_quant_mode=get_kv_quant_mode(dtypes[1]),
        )
        mtp_core = SdsaAttentionBackend.customize_spec(spec).page_size_bytes
    # The indexers' bytes per token: each built layer's own format, and the
    # config's (the smallest format if "auto") for any not built in this
    # process.
    indexers = get_layers_from_vllm_config(vllm_config, SdsaIndexerCache).values()
    dtype = getattr(model_config.hf_text_config, "sdsa_indexer_dtype", "auto")
    formats = list(INDEXER_FORMATS) if dtype == "auto" else [dtype]
    indexer_bytes = sum(layer.head_dim for layer in indexers) + max(
        num_sdsa - len(indexers), 0
    ) * min(sum(INDEXER_FORMATS[f][1:]) for f in formats)
    row = (
        indexer_bytes
        + num_sdsa * core_bytes_per_token
        + num_mtp * (mtp_core - core_bytes_per_token)
    )
    states = cdiv(num_gdp, cdiv(num_gdp, num_sdsa)) * state_bytes
    return alignment * cdiv(states, alignment * row)

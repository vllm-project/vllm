# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SDSA caches of Nemotron Shortcut. Its KV cache is block-outer (`BLHNC`):
each block is one row holding every SDSA layer's core page, then every indexer
page, or a GDP group's states at their own size."""

from dataclasses import dataclass, fields
from typing import Self

from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    MLAAttentionSpec,
)

# Suffixes of an SDSA layer's cache names (SdsaAttention's prefix + suffix).
SDSA_CORE_SUFFIX = ".core"
SDSA_INDEXER_SUFFIX = ".indexer"
SDSA_INDEXER_CACHE_SUFFIX = f"{SDSA_INDEXER_SUFFIX}.cache"
# Layer types (`layer_types` in the text config) by the cache they hold.
SDSA_LAYER_TYPES = ("full_attention", "shortcut_moe_attn")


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


def sdsa_core_cache_dtypes(vllm_config: VllmConfig) -> tuple[str, ...]:
    """The SDSA cores' KV cache dtypes: the target's, then an MTP head's own."""
    target = vllm_config.cache_config.cache_dtype
    spec_config = vllm_config.speculative_config
    draft = spec_config.kv_cache_dtype if spec_config is not None else None
    if draft is None or draft == target or not num_mtp_sdsa_layers(vllm_config):
        return (target,)
    return (target, draft)

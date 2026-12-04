# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SDSA caches of Nemotron Shortcut: their names, specs, and the layer
types that hold them."""

from dataclasses import dataclass, fields
from typing import Self

from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec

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

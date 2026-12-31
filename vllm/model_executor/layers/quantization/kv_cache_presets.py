# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Opt-in KV protection recipes inspired by arXiv:2611.30027."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class KVCachePreset:
    center_keys: bool = False
    protect_sinks: bool = False


KV_CACHE_PRESETS = {
    "layer0_bf16": KVCachePreset(),
    "layer0_bf16_key_centered": KVCachePreset(center_keys=True),
    "layer0_bf16_sink_protected": KVCachePreset(center_keys=True, protect_sinks=True),
}


def resolve_kv_cache_preset(name: str) -> KVCachePreset:
    try:
        return KV_CACHE_PRESETS[name]
    except KeyError:
        raise ValueError(
            f"Unknown kv_cache_preset {name!r}. "
            f"Choose from {', '.join(KV_CACHE_PRESETS)}."
        ) from None


def center_keys(keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Center [..., heads, tokens, channels] keys with FP32 accumulation."""
    keys = keys.float()
    mean = keys.mean(dim=-2, keepdim=True)
    return keys - mean, mean


def key_logit_correction(query: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
    """Return the unscaled q·mean term to broadcast over the centered keys."""
    return query.float() @ mean.float().transpose(-1, -2)

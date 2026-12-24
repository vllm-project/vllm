# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass

from vllm.config import VllmConfig


@dataclass(frozen=True)
class GlmLoopKVCacheOptions:
    swa: bool = True
    layer_sharding: bool = False

    @classmethod
    def from_vllm_config(cls, vllm_config: VllmConfig) -> "GlmLoopKVCacheOptions":
        additional = vllm_config.additional_config
        if not isinstance(additional, dict):
            return cls()
        values = {
            "swa": additional.get("loop_kv_cache_swa", True),
            "layer_sharding": additional.get("loop_kv_cache_layer_sharding", False),
        }
        for name, value in values.items():
            if not isinstance(value, bool):
                raise ValueError(
                    f"additional_config.loop_kv_cache_{name} must be a boolean"
                )
        return cls(**values)

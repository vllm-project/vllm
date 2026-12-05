# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layer-pattern helpers for the Kimi-Linear text config."""

from transformers import KimiLinearConfig

from vllm.transformers_utils.configs.kimi_k3 import KimiLinearDSAConfig


def get_dsa_config(config: KimiLinearConfig) -> KimiLinearDSAConfig | None:
    dsa_config = getattr(config, "dsa_config", None)
    return None if dsa_config is None else KimiLinearDSAConfig.from_dict(dsa_config)


def is_dsa_layer(config: KimiLinearConfig, layer_idx: int) -> bool:
    dsa_config = get_dsa_config(config)
    return dsa_config is not None and (layer_idx + 1) in dsa_config.dsa_layers


def is_kda_layer(config: KimiLinearConfig, layer_idx: int) -> bool:
    layer_types = config.layer_types
    return layer_idx < len(layer_types) and layer_types[layer_idx] == "linear_attention"


def is_linear_attn(config: KimiLinearConfig) -> bool:
    return "linear_attention" in config.layer_types

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online quantization (`--quantization-config` targets) of Ergo's shared
expert, which the launch fuses (MXFP8 weights or BF16)."""

from collections.abc import Mapping

from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Static


def get_online_config(vllm_config: VllmConfig) -> OnlineQuantizationConfig | None:
    quant_config = vllm_config.quant_config
    if isinstance(quant_config, OnlineQuantizationConfig):
        return quant_config
    return getattr(quant_config, "online_quantization_config", None)


def shared_expert_mxfp8(
    vllm_config: VllmConfig, linears: Mapping[str, type[LinearBase]]
) -> set[str]:
    """The shared-expert linears (prefix -> class) that online quantization
    sets to MXFP8, counted in the online quantization summary.

    Raises:
        NotImplementedError: If it selects another scheme for one of them.

    """
    config = get_online_config(vllm_config)
    if config is None:
        return set()
    out = set()
    for name, cls in linears.items():
        r = config.resolve_quant_method_cls(cls, name)
        if r is None:
            continue
        if r[3].weight != kMxfp8Static:
            raise NotImplementedError(
                f"Ergo fuses the shared expert linear {name} in BF16 or MXFP8; "
                "online quantization selects another scheme for it."
            )
        config.quantized_layers[name] = (r[0].value, r[1], r[2])
        out.add(name)
    return out

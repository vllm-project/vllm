# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantization config for Mistral Large 5."""

from typing import Any

import torch

from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.modelopt import build_linear_method
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp8Static,
)
from vllm.platforms import current_platform


class MistralLarge5QuantConfig(QuantizationConfig):
    """Packed MXFP4 routed experts, with the other linears in MXFP8 or BF16.

    Linears that checkpoints never quantize are built without a quant config.
    """

    def __init__(self, mxfp8_linears: bool) -> None:
        super().__init__()
        self.mxfp8_linears = mxfp8_linears

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "mistral_large5"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 90

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "MistralLarge5QuantConfig":
        return cls(config["mxfp8_linears"])

    def get_linear_format(self, prefix: str) -> QuantKey | None:
        return kMxfp8Static if self.mxfp8_linears else None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts):
            if current_platform.is_rocm():
                from vllm.models.mistral.mistral_large5.amd import (
                    mxfp4_routed_experts as rocm_mxfp4,
                )

                return rocm_mxfp4.MistralMxfp4Mxfp8MoEMethod(layer.moe_config)
            return Mxfp4MoEMethod(layer.moe_config)
        if isinstance(layer, LinearBase):
            if self.mxfp8_linears:
                return build_linear_method(self, "MXFP8", prefix)
            return UnquantizedLinearMethod()
        return None

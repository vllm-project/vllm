# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantization config for Mistral 5."""

import os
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
from vllm.platforms import current_platform


class Mistral5QuantConfig(QuantizationConfig):
    """Packed MXFP4 routed experts, with the other linears in MXFP8 or BF16.

    Linears that checkpoints never quantize are built without a quant config.
    """

    def __init__(self, mxfp8_linears: bool) -> None:
        super().__init__()
        self.mxfp8_linears = mxfp8_linears

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "mistral5"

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
    def from_config(cls, config: dict[str, Any]) -> "Mistral5QuantConfig":
        return cls(config["mxfp8_linears"])

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts):
            raw = os.environ.get("VLLM_MISTRAL5_COLD_EXPERTS", "0").strip()
            if current_platform.is_rocm() and raw and raw != "0":
                from vllm.models.mistral.mistral5.nvidia.rocm_cold_experts import (
                    _make_cold_method,
                )

                return _make_cold_method()(layer.moe_config)
            return Mxfp4MoEMethod(layer.moe_config)
        if isinstance(layer, LinearBase):
            if self.mxfp8_linears:
                return build_linear_method(self, "MXFP8", prefix)
            return UnquantizedLinearMethod()
        return None

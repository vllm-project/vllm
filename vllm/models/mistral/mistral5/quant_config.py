# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantization config for Mistral 5."""

from collections.abc import Mapping
from dataclasses import dataclass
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


@dataclass(frozen=True)
class Mistral5ColdExperts:
    """Cold-expert placement setting from Mistral5QuantConfig."""

    count: int
    hot_counts: str = ""


def _parse_cold_experts(value: Any) -> Mistral5ColdExperts | None:
    """Parse the cold_experts setting. None or 0 keeps all experts on the GPU."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("cold_experts must be a positive int or a mapping")
    if isinstance(value, int):
        if value < 0:
            raise ValueError("cold_experts count must not be negative")
        if value == 0:
            return None
        return Mistral5ColdExperts(value)
    if isinstance(value, Mapping):
        unknown = set(value) - {"count", "hot_counts"}
        if unknown:
            raise ValueError(f"Unknown cold_experts keys: {sorted(unknown)}")
        count = value.get("count", 0)
        if isinstance(count, bool) or not isinstance(count, int):
            raise ValueError("cold_experts.count must be an int")
        if count < 0:
            raise ValueError("cold_experts count must not be negative")
        hot_counts = value.get("hot_counts", "") or ""
        if not isinstance(hot_counts, str):
            raise ValueError("cold_experts.hot_counts must be a string path")
        if count == 0:
            if hot_counts:
                raise ValueError("cold_experts.hot_counts needs a positive count")
            return None
        return Mistral5ColdExperts(count, hot_counts.strip())
    raise ValueError("cold_experts must be a positive int or a mapping")


class Mistral5QuantConfig(QuantizationConfig):
    """Packed MXFP4 routed experts, with the other linears in MXFP8 or BF16.

    The optional cold_experts setting is {"count": N, "hot_counts": "path"}.
    It moves N routed experts per layer to pinned host memory on ROCm and is
    off when omitted or 0. Linears that checkpoints never quantize are built
    without a quant config.
    """

    def __init__(self, mxfp8_linears: bool, cold_experts: Any = None) -> None:
        super().__init__()
        self.mxfp8_linears = mxfp8_linears
        self.cold_experts = _parse_cold_experts(cold_experts)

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
        return cls(config["mxfp8_linears"], cold_experts=config.get("cold_experts"))

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts):
            if current_platform.is_rocm() and self.cold_experts is not None:
                from vllm.models.mistral.mistral5.nvidia.rocm_cold_experts import (
                    _make_cold_method,
                )

                return _make_cold_method(self.cold_experts)(layer.moe_config)
            return Mxfp4MoEMethod(layer.moe_config)
        if isinstance(layer, LinearBase):
            if self.mxfp8_linears:
                return build_linear_method(self, "MXFP8", prefix)
            return UnquantizedLinearMethod()
        return None

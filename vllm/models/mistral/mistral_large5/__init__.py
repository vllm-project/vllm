# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 5 (ML5) models."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from .nvidia.model import (
        MistralLarge5ForCausalLM,
        MistralLarge5ForConditionalGeneration,
    )
    from .nvidia.mtp import MistralLarge5MTP

__all__ = [
    "MistralLarge5ForCausalLM",
    "MistralLarge5ForConditionalGeneration",
    "MistralLarge5MTP",
]


def _implementation_module(module: str) -> Any:
    impl = "amd" if current_platform.is_rocm() else "nvidia"
    return import_module(f".{impl}.{module}", __name__)


def get_routed_experts_quant_config(quantization: str) -> type["QuantizationConfig"]:
    backend = _implementation_module("mxfp4_routed_experts")
    return {
        backend.ML5_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION: (
            backend.MistralModelOptMxfp4Mxfp8RoutedExpertsConfig
        ),
        backend.ML5_BF16_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION: (
            backend.MistralBf16Mxfp4Mxfp8RoutedExpertsConfig
        ),
    }[quantization]


def configure_checkpoint(vllm_config: "VllmConfig") -> None:
    if current_platform.is_rocm():
        from .amd import verify_device

        verify_device()
    _implementation_module("fp8_scales").exclude_ml5_modules_without_fp8_scales(
        vllm_config
    )


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = "mtp" if name == "MistralLarge5MTP" else "model"
    return getattr(_implementation_module(module), name)

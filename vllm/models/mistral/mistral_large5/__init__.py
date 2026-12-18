# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 5 (ML5) models. Exports load lazily, so that importing the
quantization config does not import the models."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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


def __getattr__(name: str) -> Any:
    if name in __all__:
        from vllm.platforms import current_platform

        impl = "amd" if current_platform.is_rocm() else "nvidia"
        module = "mtp" if name == "MistralLarge5MTP" else "model"
        return getattr(import_module(f"{__name__}.{impl}.{module}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

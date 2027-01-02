# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5 models. Exports load lazily, so that importing the
quantization config does not import the models."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .nvidia.model import (
        Mistral5ForCausalLM,
        Mistral5ForConditionalGeneration,
    )
    from .nvidia.mtp import Mistral5MTP

__all__ = [
    "Mistral5ForCausalLM",
    "Mistral5ForConditionalGeneration",
    "Mistral5MTP",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from vllm.platforms import current_platform

        impl = "amd" if current_platform.is_rocm() else "nvidia"
        module = "mtp" if name == "Mistral5MTP" else "model"
        return getattr(import_module(f"{__name__}.{impl}.{module}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

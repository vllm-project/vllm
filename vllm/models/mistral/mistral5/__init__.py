# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5 models. Exports load lazily, so that importing the
quantization config does not import the models."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from vllm.platforms import current_platform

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


def _implementation_module(module: str) -> Any:
    impl = "xpu" if current_platform.is_xpu() else "nvidia"
    return import_module(f".{impl}.{module}", __name__)


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = "mtp" if name == "Mistral5MTP" else "model"
    return getattr(_implementation_module(module), name)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo: platform-specific implementations live under `nvidia/` and `amd/`;
the config and strict thinking are shared."""

from typing import TYPE_CHECKING

from vllm.platforms import current_platform

if TYPE_CHECKING:
    from .nvidia.model import ErgoForCausalLM

__all__ = ["ErgoForCausalLM"]


def __getattr__(name: str):
    if name in __all__:
        if current_platform.is_rocm():
            from .amd.model import ErgoForCausalLM
        else:
            from .nvidia.model import ErgoForCausalLM

        return ErgoForCausalLM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

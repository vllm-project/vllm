# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy, platform-specific Ergo model entry point."""

from typing import TYPE_CHECKING

from vllm.platforms import current_platform

if TYPE_CHECKING:
    from .nvidia.model import ErgoForCausalLM

__all__ = ["ErgoForCausalLM"]


def __getattr__(name: str):
    if name == "ErgoForCausalLM":
        if current_platform.is_rocm():
            from .amd.model import ErgoForCausalLM as AmdErgoForCausalLM

            return AmdErgoForCausalLM
        if current_platform.is_xpu():
            from .xpu.model import ErgoForCausalLM as XpuErgoForCausalLM

            return XpuErgoForCausalLM
        from .nvidia.model import ErgoForCausalLM as NvidiaErgoForCausalLM

        return NvidiaErgoForCausalLM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

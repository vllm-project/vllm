# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo: platform-specific implementations live under `nvidia/` and `xpu/`;
the config and strict thinking are shared."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .nvidia.model import ErgoForCausalLM

__all__ = ["ErgoForCausalLM"]


def __getattr__(name: str):
    if name in __all__:
        from vllm.platforms import current_platform

        if current_platform.is_xpu():
            from .xpu import model
        else:
            from .nvidia import model  # type: ignore[no-redef]

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

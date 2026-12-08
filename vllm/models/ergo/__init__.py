# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo: platform-specific implementations live under `nvidia/`; the config
and strict thinking are shared."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .nvidia.model import ErgoForCausalLM

__all__ = ["ErgoForCausalLM"]


def __getattr__(name: str):
    if name in __all__:
        from .nvidia import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

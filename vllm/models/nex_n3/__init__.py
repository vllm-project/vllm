# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nex-N3 support built on DeepSeek V4 components."""

from typing import Any

__all__ = ["NexN3ForCausalLM"]


def __getattr__(name: str) -> Any:
    """Keep entry-point imports lazy for shared DSV4 component imports."""
    if name == "NexN3ForCausalLM":
        from .nvidia.model import NexN3ForCausalLM

        return NexN3ForCausalLM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

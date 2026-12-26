# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA1 model entry point.

This module re-exports the model class for the current platform.
"""

from typing import TYPE_CHECKING

from vllm.platforms import current_platform

if TYPE_CHECKING or not current_platform.is_xpu():
    from .nvidia.model import ZayaForCausalLM
else:
    from .xpu.model import ZayaForCausalLM

__all__ = ["ZayaForCausalLM"]

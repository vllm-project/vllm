# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA1 model entry point.

The implementation lives under `nvidia/` (Blackwell and Hopper kernels, with
generic Triton/PyTorch paths elsewhere); this module re-exports the classes the
model registry uses.
"""

from .nvidia.model import ZayaForCausalLM

__all__ = ["ZayaForCausalLM"]

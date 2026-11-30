# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Intel XPU copy of `vllm/models/beam/amd/__init__.py` at 8d6dfa4a69."""

from .dflash2 import DFlash2BeamForCausalLM
from .model import BeamForCausalLM

__all__ = ["BeamForCausalLM", "DFlash2BeamForCausalLM"]

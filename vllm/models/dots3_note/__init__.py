# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dots3Note model entry point.

XPU uses its own copy under `xpu/`; all other platforms use `nvidia/`.
"""

from typing import TYPE_CHECKING

from vllm.platforms import current_platform

if TYPE_CHECKING or not current_platform.is_xpu():
    from .nvidia.mtp import Dots3NoteMTP
    from .nvidia.multimodal import Dots3NoteForCausalLM
else:
    from .xpu.mtp import Dots3NoteMTP  # type: ignore[assignment]
    from .xpu.multimodal import Dots3NoteForCausalLM  # type: ignore[assignment]

__all__ = ["Dots3NoteForCausalLM", "Dots3NoteMTP"]

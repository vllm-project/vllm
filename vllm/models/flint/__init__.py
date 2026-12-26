# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flint model entry point.

XPU uses `xpu/model.py` (vLLM's shared layers plus XPU copies of Flint's
Triton kernels, no FlashInfer or CUDA kernels); every other platform uses
`model.py`.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import FlintForCausalLM

__all__ = ["FlintForCausalLM"]


def __getattr__(name: str):
    # Lazy so that resolving FlintConfig does not import CUDA kernels.
    if name in __all__:
        from vllm.platforms import current_platform

        if current_platform.is_xpu():
            from .xpu import model
        else:
            from . import model  # type: ignore[no-redef]

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4 with a shared decoder region.

Platform-specific implementations live in `.nvidia` (CUDA) and `.amd` (ROCm)
and are imported lazily via `__getattr__`, so config hooks can import
`.common.layout` without pulling in backend model code.
"""

from importlib import import_module
from typing import Any

from vllm.platforms import current_platform

__all__ = ["GlmLoopForCausalLM", "GlmLoopMTP"]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if current_platform.is_cuda():
        pkg = ".nvidia"
    elif current_platform.is_rocm():
        pkg = ".amd"
    else:
        raise NotImplementedError(
            "GLM LoopLM is only implemented for CUDA and ROCm"
        )
    submod = "model" if name == "GlmLoopForCausalLM" else "mtp"
    return getattr(import_module(f"{pkg}.{submod}", __name__), name)

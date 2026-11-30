# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron-H (`nemotron_h`): the parts of speculators that are specific to it.

The model itself is `vllm.model_executor.models.nemotron_h`. This package holds
the SoloSpec draft pass for it (`solospec_config`, `common/solospec.py`), with
fused draft kernels on NVIDIA GPUs (`nvidia/`).
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .nvidia.solospec import NemotronHSoloSpecSpeculator

__all__ = ["NemotronHSoloSpecSpeculator"]


def __getattr__(name: str) -> Any:
    """Load speculator code only when requested, keeping config imports light."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from vllm.platforms import current_platform

    # The fused draft kernels are CUDA kernels.
    platform = "nvidia" if current_platform.is_cuda() else "common"
    modules = {"NemotronHSoloSpecSpeculator": f".{platform}.solospec"}
    cls = getattr(import_module(modules[name], __name__), name)
    globals()[name] = cls
    return cls

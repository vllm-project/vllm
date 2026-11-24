# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron-H model entry point.

The model and its MTP head are platform independent (`common/`). The SoloSpec
draft pass (`solospec_config`, `common/solospec.py`) has fused draft kernels on
NVIDIA GPUs (`nvidia/`).
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .common.model import NemotronHForCausalLM
    from .common.mtp import NemotronHMTP
    from .nvidia.solospec import NemotronHSoloSpecSpeculator

__all__ = ["NemotronHForCausalLM", "NemotronHMTP", "NemotronHSoloSpecSpeculator"]


def __getattr__(name: str) -> Any:
    """Load model code only when requested, keeping config imports light."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from vllm.platforms import current_platform

    # The fused draft kernels are CUDA kernels.
    platform = "nvidia" if current_platform.is_cuda() else "common"
    modules = {
        "NemotronHForCausalLM": ".common.model",
        "NemotronHMTP": ".common.mtp",
        "NemotronHSoloSpecSpeculator": f".{platform}.solospec",
    }
    cls = getattr(import_module(modules[name], __name__), name)
    globals()[name] = cls
    return cls

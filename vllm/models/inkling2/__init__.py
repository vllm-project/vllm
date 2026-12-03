# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2: platform-specific implementations live under `nvidia/` and
`xpu/` (Intel GPUs); configs, processing, quantization metadata
and the DSpark speculator are shared."""

from vllm.platforms import current_platform

# Pick the per-platform implementation. The NVIDIA branch is the static
# default that mypy sees; the XPU branch overrides it at runtime.
if current_platform.is_xpu():
    from .xpu.dspark import Inkling2DSparkModel  # type: ignore[assignment]
    from .xpu.loop import (  # type: ignore[assignment]
        Inkling2LoopForConditionalGeneration,
    )
    from .xpu.model import (  # type: ignore[assignment]
        Inkling2ForConditionalGeneration,
    )
else:
    from .nvidia.dspark import Inkling2DSparkModel
    from .nvidia.loop import Inkling2LoopForConditionalGeneration
    from .nvidia.model import Inkling2ForConditionalGeneration

__all__ = [
    "Inkling2DSparkModel",
    "Inkling2ForConditionalGeneration",
    "Inkling2LoopForConditionalGeneration",
]

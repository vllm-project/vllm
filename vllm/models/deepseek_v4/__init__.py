# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4 model — hardware-isolated entry point.

The actual implementation lives under `nvidia/` and `amd/`; this module
picks the right one for the current platform on first attribute access, so
that importing `quant_config` does not pull in the model code.
"""

from typing import TYPE_CHECKING, Any

from .quant_config import DeepseekV4FP8Config

if TYPE_CHECKING:
    from .common.vl_model import DeepseekV4ForConditionalGeneration
    from .nvidia.dspark import DSparkDeepseekV4ForCausalLM
    from .nvidia.model import DeepseekV4ForCausalLM
    from .nvidia.mtp import DeepSeekV4MTP

__all__ = [
    "DSparkDeepseekV4ForCausalLM",
    "DeepSeekV4MTP",
    "DeepseekV4FP8Config",
    "DeepseekV4ForCausalLM",
    "DeepseekV4ForConditionalGeneration",
]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from vllm.platforms import current_platform

    if current_platform.is_rocm():
        from .amd.dspark import DSparkDeepseekV4ForCausalLM
        from .amd.model import DeepseekV4ForCausalLM
        from .amd.mtp import DeepSeekV4MTP
        from .common.vl_model import DeepseekV4ForConditionalGeneration
    elif current_platform.is_xpu():
        from .vl_stub import DeepseekV4ForConditionalGeneration
        from .xpu.dspark import DSparkDeepseekV4ForCausalLM
        from .xpu.model import DeepseekV4ForCausalLM
        from .xpu.mtp import DeepSeekV4MTP
    elif current_platform.is_cpu():
        from .cpu.dspark import DSparkDeepseekV4ForCausalLM
        from .cpu.model import DeepseekV4ForCausalLM
        from .cpu.mtp import DeepSeekV4MTP
        from .vl_stub import DeepseekV4ForConditionalGeneration
    else:
        from .common.vl_model import DeepseekV4ForConditionalGeneration
        from .nvidia.dspark import DSparkDeepseekV4ForCausalLM
        from .nvidia.model import DeepseekV4ForCausalLM
        from .nvidia.mtp import DeepSeekV4MTP
    return {
        "DSparkDeepseekV4ForCausalLM": DSparkDeepseekV4ForCausalLM,
        "DeepSeekV4MTP": DeepSeekV4MTP,
        "DeepseekV4ForCausalLM": DeepseekV4ForCausalLM,
        "DeepseekV4ForConditionalGeneration": DeepseekV4ForConditionalGeneration,
    }[name]

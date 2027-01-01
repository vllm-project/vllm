# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.platforms import current_platform

if current_platform.is_xpu():
    from .xpu.model import Glm5NextForCausalLM, Glm5NextForConditionalGeneration
    from .xpu.mtp import Glm5NextMTP
else:
    from .common.model import Glm5NextForCausalLM, Glm5NextForConditionalGeneration
    from .common.mtp import Glm5NextMTP

__all__ = [
    "Glm5NextForCausalLM",
    "Glm5NextForConditionalGeneration",
    "Glm5NextMTP",
]

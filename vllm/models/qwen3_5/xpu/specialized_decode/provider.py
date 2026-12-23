# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused MoE as a specialized decode provider of the seam.

It wires itself (post-load hooks and its model state, ``hooks.py``), so the
provider has no ``build``: the seam only uses it for the static selection and
the stage-1 refusal. A plugin provider (priority 100) wins over it when it can
serve the deployment."""

from vllm.model_executor.specialized_decode import (
    DecodeProvider,
    register_decode_provider,
)

from . import FUSED_MOE
from .config import deployment_reasons

ARCHITECTURES = ("Qwen3_5MoeForCausalLM", "Qwen3_5MoeForConditionalGeneration")
PRIORITY = 10


def register() -> None:
    provider = DecodeProvider(
        name=FUSED_MOE,
        config_reasons=deployment_reasons,
        priority=PRIORITY,
        description="Qwen3.5 / Qwen3.6 MoE: fused routed + shared expert decode",
    )
    for arch in ARCHITECTURES:
        register_decode_provider(arch, "xpu", provider)

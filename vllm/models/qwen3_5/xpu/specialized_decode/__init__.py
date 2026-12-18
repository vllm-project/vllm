# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in small-row MoE fusion over the Qwen3.5 XPU eager backbone.

Post-load hooks bind qualified weights; ineligible steps use the stock layer.
This package does not replace the model's whole decode step.
"""

from vllm.model_executor.specialized_decode import (
    DecodeProvider,
    register_decode_provider,
)

MAX_DECODE_ROWS = 8
MAX_ROUTED_ROWS = 512


def _deployment_reasons(config) -> list[str]:
    from .config import deployment_reasons

    return deployment_reasons(config)


# Keep stage-level execution in the existing weight hooks and hybrid ModelState.
FUSED_MOE = DecodeProvider(name="xpu_fused_moe", config_reasons=_deployment_reasons)


def register_fused_moe() -> None:
    for arch in ("Qwen3_5MoeForCausalLM", "Qwen3_5MoeForConditionalGeneration"):
        register_decode_provider(arch, "xpu", FUSED_MOE)


def uses_fused_moe(model) -> bool:
    return getattr(model, "decode_provider", None) is FUSED_MOE

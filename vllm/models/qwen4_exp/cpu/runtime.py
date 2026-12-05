# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime requirements for the Qwen4Exp CPU implementation."""

from functools import cache
from typing import TYPE_CHECKING

import torch

from vllm.platforms import current_platform
from vllm.platforms.interface import CpuArchEnum
from vllm.triton_utils import HAS_TRITON

if TYPE_CHECKING:
    from vllm.config import VllmConfig


@cache
def has_active_triton_cpu_backend() -> bool:
    """Return whether Triton's selected runtime target is CPU."""
    if not HAS_TRITON:
        return False
    try:
        from triton.runtime import driver

        return driver.active.get_current_target().backend == "cpu"
    except Exception:
        return False


def verify_cpu_config(vllm_config: "VllmConfig") -> None:
    """Reject runtime configurations unsupported by Qwen4Exp on CPU."""
    if current_platform.get_cpu_architecture() != CpuArchEnum.X86:
        raise NotImplementedError("Qwen4Exp CPU support currently requires x86-64.")
    if not (
        torch.cpu._is_amx_tile_supported()
        and hasattr(torch.ops._C, "qsa_sparse_attention_cpu")
    ):
        raise NotImplementedError(
            "Qwen4Exp CPU support requires an x86-64 CPU with AMX support."
        )
    if (
        vllm_config.model_config.hf_text_config.ple_layer_ids
        and vllm_config.parallel_config.pipeline_parallel_size > 1
    ):
        raise NotImplementedError(
            "Qwen4Exp CPU N-gram PLE embedding requires pipeline_parallel_size=1."
        )
    if vllm_config.speculative_config is not None:
        raise NotImplementedError(
            "Qwen4Exp CPU support does not yet support speculative decoding."
        )
    if vllm_config.lora_config is not None:
        raise NotImplementedError("Qwen4Exp CPU support does not yet support LoRA.")
    if vllm_config.model_config.dtype != torch.bfloat16:
        raise NotImplementedError("Qwen4Exp CPU support currently requires BF16.")
    if vllm_config.parallel_config.use_sequence_parallel_moe:
        raise NotImplementedError(
            "Qwen4Exp CPU support does not support sequence-parallel MoE."
        )
    if vllm_config.cache_config is not None and vllm_config.cache_config.use_replayssm:
        raise NotImplementedError("Qwen4Exp CPU support does not support ReplaySSM.")
    if not has_active_triton_cpu_backend():
        raise ValueError(
            "Qwen4Exp on CPU requires Triton with an active CPU backend. "
            "Use the official x86 CPU build or image containing Triton-CPU."
        )
    multimodal_config = vllm_config.model_config.multimodal_config
    if multimodal_config is not None and not multimodal_config.language_model_only:
        raise NotImplementedError(
            "Qwen4Exp CPU support is text-only; pass --language-model-only."
        )

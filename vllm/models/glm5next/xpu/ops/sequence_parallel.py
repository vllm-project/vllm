# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Residual sequence parallelism helpers for GLM 5.3 Flash Next on XPU."""

from vllm import envs
from vllm.config import CUDAGraphMode, VllmConfig


def residual_sp_min_tokens(vllm_config: VllmConfig) -> int:
    """Smallest batch that shards the residual stream. It stays above the
    largest graph capture size so captured graphs never see a sharded stream."""
    compilation_config = vllm_config.compilation_config
    max_graph_tokens = (
        compilation_config.max_cudagraph_capture_size or 0
        if compilation_config.cudagraph_mode != CUDAGraphMode.NONE
        else 0
    )
    return max(envs.VLLM_RESIDUAL_SP_MIN_TOKENS, max_graph_tokens + 1)


def residual_sp_enabled(vllm_config: VllmConfig) -> bool:
    """Whether the residual stream may be sharded across TP ranks."""
    parallel_config = vllm_config.parallel_config
    speculative_config = vllm_config.speculative_config
    return (
        parallel_config.enable_hc_sp
        and parallel_config.tensor_parallel_size > 1
        and parallel_config.pipeline_parallel_size == 1
        and not parallel_config.use_sequence_parallel_moe
        and parallel_config.prefill_context_parallel_size == 1
        and parallel_config.decode_context_parallel_size == 1
        # LoRA wrappers bypass the projections the SP flow calls directly.
        and vllm_config.lora_config is None
        and (
            speculative_config is None or not speculative_config.uses_aux_hidden_states
        )
        and not envs.VLLM_BATCH_INVARIANT
        and vllm_config.model_config.hf_text_config.mhc
    )

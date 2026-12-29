# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HC sequence parallelism (SP) for DeepSeek-V4 on XPU.

SP is decided per batch: small batches keep the stream replicated unless MoE SP
is enabled. The model publishes the decision and unpadded token count in the
forward context.
"""

from types import ModuleType

import torch

from vllm import envs
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.models.common.ops.sequence_parallel import (
    is_sequence_parallel_active,
    sp_all_gather,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.models.deepseek_v4.xpu import shardq

logger = init_logger(__name__)


def is_hc_sequence_parallel_enabled(
    vllm_config: VllmConfig, shardq_module: ModuleType = shardq
) -> bool:
    parallel_config = vllm_config.parallel_config
    enabled = (
        parallel_config.tensor_parallel_size > 1
        and (parallel_config.enable_hc_sp or parallel_config.use_sequence_parallel_moe)
        # LoRA wrappers bypass the projections the fused SP ops call directly.
        and vllm_config.lora_config is None
        and not envs.VLLM_BATCH_INVARIANT
    )
    if enabled and shardq_module.is_enabled(vllm_config):
        # ShardQ replicates wo_b and needs every token on every rank.
        logger.warning_once(
            "SP ShardQ is enabled; disabling DeepSeek-V4/V4.1 HC sequence parallelism."
        )
        return False
    return enabled


def get_hc_sp_min_tokens(vllm_config: VllmConfig) -> int:
    # Keep SP inactive up to the largest graph capture size so captured graphs
    # never use AG-GEMM/GEMM-RS (nor, without MoE SP, a sharded stream).
    compilation_config = vllm_config.compilation_config
    max_graph_tokens = (
        compilation_config.max_cudagraph_capture_size or 0
        if compilation_config.cudagraph_mode != CUDAGraphMode.NONE
        else 0
    )
    return max(envs.VLLM_RESIDUAL_SP_MIN_TOKENS, max_graph_tokens + 1)


def update_hc_sp_state(
    always_sharded: bool, enabled: bool, full_num_tokens: int, min_tokens: int
) -> bool:
    """Publish this step's SP state and return whether the stream is sharded.

    MoE SP always shards the stream, but only batches above the threshold use
    the AG-GEMM/GEMM-RS projections (`is_hc_sp_active`).
    """
    active = envs.VLLM_RESIDUAL_SP_MIN_TOKENS > 0 and is_sequence_parallel_active(
        enabled, full_num_tokens, min_tokens
    )
    sharded = always_sharded or active
    get_forward_context().additional_kwargs.update(
        hc_sp_active=active, hc_sp_sharded=sharded, full_num_tokens=full_num_tokens
    )
    return sharded


def is_hc_sp_active() -> bool:
    return get_forward_context().additional_kwargs.get("hc_sp_active", False)


def is_hc_sp_sharded() -> bool:
    return get_forward_context().additional_kwargs.get("hc_sp_sharded", False)


def get_full_num_tokens() -> int:
    return get_forward_context().additional_kwargs["full_num_tokens"]


def sp_gather(x: torch.Tensor, active: bool, num_tokens: int) -> torch.Tensor:
    return sp_all_gather(x)[:num_tokens] if active else x


def sp_combine(x: torch.Tensor, is_partial: bool, active: bool) -> torch.Tensor:
    """Combine per-rank outputs computed on full tokens.

    Partial sums are reduced across TP ranks; complete outputs are kept as is.
    Under SP the result is this rank's token shard.
    """
    if active:
        return sp_reduce_scatter(x) if is_partial else sp_shard(x)
    return tensor_model_parallel_all_reduce(x) if is_partial else x

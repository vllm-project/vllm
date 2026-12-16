# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Token-sharded residual stream for large Ergo forwards on ROCm: each TP rank
keeps its `sp_shard` rows between the collectives, and the all-reduces become
`sp_reduce_scatter`s and `sp_all_gather`s."""

from vllm import envs
from vllm.config import VllmConfig


def token_sharded_stream_supported(vllm_config: VllmConfig) -> bool:
    """Whether the residual stream may be sharded by token across the TP ranks."""
    pc = vllm_config.parallel_config
    return (
        envs.VLLM_RESIDUAL_SP_MIN_TOKENS > 0
        and pc.enable_expert_parallel
        and pc.tensor_parallel_size > 1
        and pc.data_parallel_size == 1
        and pc.pipeline_parallel_size == 1
        and pc.prefill_context_parallel_size == 1
        and pc.decode_context_parallel_size == 1
        and not pc.use_sequence_parallel_moe
        # QuickReduce only implements all-reduce.
        and envs.VLLM_ROCM_QUICK_REDUCE_QUANTIZATION == "NONE"
    )

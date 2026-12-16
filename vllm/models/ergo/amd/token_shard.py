# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Token-sharded residual stream for large Ergo forwards on ROCm: each TP rank
keeps `ceil(T / tp)` rows between the collectives, and the all-reduces become
reduce-scatters and all-gathers."""

import torch

from vllm import envs
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_reduce_scatter,
)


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


class TokenShard:
    """Current TP rank's rows of a token-sharded residual stream."""

    __slots__ = ("num_tokens", "rows", "start", "world")

    def __init__(self, num_tokens: int) -> None:
        self.world = get_tensor_model_parallel_world_size()
        self.num_tokens = num_tokens
        self.rows = -(-num_tokens // self.world)
        self.start = get_tensor_model_parallel_rank() * self.rows

    def local(self, x: torch.Tensor) -> torch.Tensor:
        part = x[self.start : self.start + self.rows]
        if part.shape[0] < self.rows:
            part = torch.cat(
                [part, part.new_zeros((self.rows - part.shape[0], *part.shape[1:]))]
            )
        return part.contiguous()

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        return tensor_model_parallel_all_gather(x.contiguous(), 0)[: self.num_tokens]

    def reduce_scatter(self, x: torch.Tensor) -> torch.Tensor:
        pad = self.rows * self.world - x.shape[0]
        if pad:
            x = torch.cat([x, x.new_zeros((pad, *x.shape[1:]))])
        return tensor_model_parallel_reduce_scatter(x.contiguous(), 0)

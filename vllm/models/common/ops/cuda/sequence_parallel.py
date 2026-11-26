# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.config import CompilationMode, CUDAGraphMode, VllmConfig
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.models.common.ops.sequence_parallel import (
    _FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK,
    _has_fused_all_gather_matmul,
)


def _supports_fused_sp_config(vllm_config: VllmConfig) -> bool:
    if envs.VLLM_RESIDUAL_SP_MIN_TOKENS <= 0 or envs.VLLM_BATCH_INVARIANT:
        return False

    parallel = vllm_config.parallel_config
    if (
        parallel.tensor_parallel_size <= 1
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.use_ubatching
    ):
        return False

    # Fused projections access BF16 weights directly, bypassing LoRA and quantization.
    speculative = vllm_config.speculative_config
    return (
        vllm_config.model_config.dtype == torch.bfloat16
        and vllm_config.quant_config is None
        and vllm_config.lora_config is None
        and vllm_config.compilation_config.mode == CompilationMode.NONE
        and (speculative is None or not speculative.uses_aux_hidden_states)
    )


def _all_ranks_support_sp_fusion() -> bool:
    tp = get_tp_group()
    symm_mem = getattr(tp.device_communicator, "symm_mem_comm", None)
    # Symmetric memory setup can fail locally. All ranks must agree on fusion.
    supported = torch.tensor(
        symm_mem is not None
        and not symm_mem.disabled
        and _has_fused_all_gather_matmul()
        and hasattr(torch.ops.symm_mem, "fused_matmul_reduce_scatter"),
        dtype=torch.int32,
        device="cpu",
    )
    dist.all_reduce(supported, op=dist.ReduceOp.MIN, group=tp.cpu_group)
    return bool(supported.item())


def _fused_sp_min_tokens(vllm_config: VllmConfig) -> int:
    compilation_config = vllm_config.compilation_config
    max_graph_tokens = (
        compilation_config.max_cudagraph_capture_size or 0
        if compilation_config.cudagraph_mode != CUDAGraphMode.NONE
        else 0
    )
    # Padding to a multiple of TP can supply the last row of each shard.
    tp_size = vllm_config.parallel_config.tensor_parallel_size
    first_fused_batch = (_FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK - 1) * tp_size + 1
    return max(
        envs.VLLM_RESIDUAL_SP_MIN_TOKENS, max_graph_tokens + 1, first_fused_batch
    )


def init_fused_sp_min_tokens(vllm_config: VllmConfig) -> int | None:
    if not _supports_fused_sp_config(vllm_config):
        return None
    if not _all_ranks_support_sp_fusion():
        return None
    return _fused_sp_min_tokens(vllm_config)


def use_fused_sp(num_tokens: int, min_tokens: int | None) -> bool:
    if min_tokens is None or num_tokens < min_tokens:
        return False
    if (
        is_forward_context_available()
        and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE
    ):
        return False
    return not torch.cuda.is_current_stream_capturing()

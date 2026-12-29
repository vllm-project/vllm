# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import lru_cache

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


@lru_cache
def _has_fused_matmul_reduce_scatter() -> bool:
    try:
        import torch.distributed._symmetric_memory  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch.ops.symm_mem, "fused_matmul_reduce_scatter")


def _supports_sp_fusion() -> bool:
    tp = get_tp_group()
    symm_mem = getattr(tp.device_communicator, "symm_mem_comm", None)
    enabled = symm_mem is not None and not symm_mem.disabled
    # Symmetric memory setup can fail locally. All ranks must use the same
    # collective for each projection, including ranks without symmetric memory.
    supported = torch.tensor(
        enabled
        and _has_fused_all_gather_matmul()
        and _has_fused_matmul_reduce_scatter(),
        dtype=torch.int32,
        device="cpu",
    )
    dist.all_reduce(supported, op=dist.ReduceOp.MIN, group=tp.cpu_group)
    return bool(supported.item())


def fused_sp_min_tokens(vllm_config: VllmConfig) -> int | None:
    """Dense SP is dynamic. MoE can fuse attention only on its existing SP path."""
    parallel_config = vllm_config.parallel_config
    compilation_config = vllm_config.compilation_config
    speculative_config = vllm_config.speculative_config
    model_type = vllm_config.model_config.hf_text_config.model_type
    if not (
        envs.VLLM_RESIDUAL_SP_MIN_TOKENS > 0
        and parallel_config.tensor_parallel_size > 1
        and parallel_config.pipeline_parallel_size == 1
        and parallel_config.prefill_context_parallel_size == 1
        and parallel_config.decode_context_parallel_size == 1
        and (
            model_type == "qwen3_5_text"
            or (
                model_type == "qwen3_5_moe_text"
                and parallel_config.use_sequence_parallel_moe
            )
        )
        and vllm_config.model_config.dtype == torch.bfloat16
        and vllm_config.quant_config is None
        and compilation_config.mode == CompilationMode.NONE
        and not parallel_config.use_ubatching
        # LoRA wrappers do not use the explicit SP projections.
        and vllm_config.lora_config is None
        and (
            speculative_config is None or not speculative_config.uses_aux_hidden_states
        )
        and not envs.VLLM_BATCH_INVARIANT
        and _supports_sp_fusion()
    ):
        return None

    max_graph_tokens = (
        compilation_config.max_cudagraph_capture_size or 0
        if compilation_config.cudagraph_mode != CUDAGraphMode.NONE
        else 0
    )
    # Padding to a multiple of TP can supply the last row of each shard.
    first_fused_batch = (
        _FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK - 1
    ) * parallel_config.tensor_parallel_size + 1
    return max(
        envs.VLLM_RESIDUAL_SP_MIN_TOKENS, max_graph_tokens + 1, first_fused_batch
    )


def use_fused_sp(num_tokens: int, min_tokens: int | None) -> bool:
    if min_tokens is None or num_tokens < min_tokens:
        return False
    if (
        is_forward_context_available()
        and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE
    ):
        return False
    return not torch.cuda.is_current_stream_capturing()

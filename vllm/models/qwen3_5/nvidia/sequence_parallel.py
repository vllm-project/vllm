# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import lru_cache
from typing import NamedTuple

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.config import CompilationMode, CUDAGraphMode, VllmConfig
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.models.common.ops.sequence_parallel import (
    _FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK,
    _has_fused_all_gather_matmul,
    is_sequence_parallel_active,
)
from vllm.utils.math_utils import cdiv


class CudaSPFusion(NamedTuple):
    ag_gemm: bool = False
    gemm_rs: bool = False


@lru_cache
def _has_fused_matmul_reduce_scatter() -> bool:
    try:
        import torch.distributed._symmetric_memory  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch.ops.symm_mem, "fused_matmul_reduce_scatter")


def _get_sp_fusion() -> CudaSPFusion:
    tp = get_tp_group()
    symm_mem = getattr(tp.device_communicator, "symm_mem_comm", None)
    enabled = symm_mem is not None and not symm_mem.disabled
    # Symmetric memory setup can fail locally. All ranks must use the same
    # collective for each projection, including ranks without symmetric memory.
    supported = torch.tensor(
        [
            enabled and _has_fused_all_gather_matmul(),
            enabled and _has_fused_matmul_reduce_scatter(),
        ],
        dtype=torch.int32,
        device="cpu",
    )
    dist.all_reduce(supported, op=dist.ReduceOp.MIN, group=tp.cpu_group)
    return CudaSPFusion(bool(supported[0]), bool(supported[1]))


def _use_residual_sequence_parallel(vllm_config: VllmConfig) -> bool:
    """Whether dense Qwen3.5 may shard its residual stream; other setups run
    plain TP."""
    parallel_config = vllm_config.parallel_config
    compilation_config = vllm_config.compilation_config
    speculative_config = vllm_config.speculative_config
    return (
        envs.VLLM_RESIDUAL_SP_MIN_TOKENS > 0
        and parallel_config.tensor_parallel_size > 1
        and parallel_config.pipeline_parallel_size == 1
        and parallel_config.prefill_context_parallel_size == 1
        and parallel_config.decode_context_parallel_size == 1
        and vllm_config.model_config.hf_text_config.model_type == "qwen3_5_text"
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
    )


class ResidualSPModelMixin:
    """Residual SP configuration for a dense Qwen3.5 decoder stack."""

    def _init_residual_sp(self, vllm_config: VllmConfig) -> None:
        self.use_residual_sequence_parallel = _use_residual_sequence_parallel(
            vllm_config
        )
        compilation_config = vllm_config.compilation_config
        # Keep batches that fit the graph capture range on the TP path.
        max_graph_tokens = (
            compilation_config.max_cudagraph_capture_size or 0
            if compilation_config.cudagraph_mode != CUDAGraphMode.NONE
            else 0
        )
        self.residual_sp_min_tokens = max(
            envs.VLLM_RESIDUAL_SP_MIN_TOKENS, max_graph_tokens + 1
        )
        self.residual_sp_fusion = (
            _get_sp_fusion() if self.use_residual_sequence_parallel else CudaSPFusion()
        )

    def _is_residual_sp_active(self, num_tokens: int) -> bool:
        """Decide whether this forward runs residual SP."""
        active = is_sequence_parallel_active(
            self.use_residual_sequence_parallel
            and self.residual_sp_fusion.ag_gemm
            and self.residual_sp_fusion.gemm_rs,
            num_tokens,
            self.residual_sp_min_tokens,
        )
        active = active and (
            cdiv(num_tokens, get_tp_group().world_size)
            >= _FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK
        )
        if active and is_forward_context_available():
            active = get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
        return active and not torch.cuda.is_current_stream_capturing()

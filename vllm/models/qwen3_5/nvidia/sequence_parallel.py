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
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.models.common.ops.sequence_parallel import (
    _has_fused_all_gather_matmul,
    can_sp_all_gather_matmul,
    is_sequence_parallel_active,
    sp_all_gather,
    sp_all_gather_matmul,
    sp_reduce_scatter,
)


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


def _agree_sp_fusion(
    group: dist.ProcessGroup, local: CudaSPFusion | None
) -> CudaSPFusion | None:
    """None requires plain TP. An empty fusion still allows unfused SP."""
    supported = torch.tensor(
        [local is not None, *(local or CudaSPFusion())],
        dtype=torch.int32,
        device="cpu",
    )
    dist.all_reduce(supported, op=dist.ReduceOp.MIN, group=group)
    if not supported[0]:
        return None
    return CudaSPFusion(bool(supported[1]), bool(supported[2]))


def _local_sp_fusion(vllm_config: VllmConfig) -> CudaSPFusion | None:
    symm_mem = getattr(get_tp_group().device_communicator, "symm_mem_comm", None)
    enabled = symm_mem is not None and not symm_mem.disabled
    if vllm_config.quant_config is not None:
        from .fp8_sequence_parallel import _pipelines, supports_fp8_sp

        if not supports_fp8_sp(vllm_config.quant_config):
            return None
        enabled = enabled and _pipelines() is not None
    return CudaSPFusion(
        enabled and _has_fused_all_gather_matmul(),
        enabled and _has_fused_matmul_reduce_scatter(),
    )


def ag_gemm(
    linear: ColumnParallelLinear,
    x: torch.Tensor,
    num_tokens: int,
    fused: bool,
) -> torch.Tensor:
    if fused and linear.weight.dtype == torch.float8_e4m3fn:
        from .fp8_sequence_parallel import fp8_ag_gemm

        output = fp8_ag_gemm(linear, x, num_tokens)
        if output is not None:
            return output
    if fused and can_sp_all_gather_matmul(x, linear.weight):
        output = sp_all_gather_matmul(x, linear.weight)[:num_tokens]
        if linear.bias is not None and not linear.skip_bias_add:
            output = output + linear.bias
        return output
    output, _ = linear(sp_all_gather(x)[:num_tokens])
    return output


def gemm_rs(linear: RowParallelLinear, x: torch.Tensor, fused: bool) -> torch.Tensor:
    weight = linear.weight
    if fused and weight.dtype == torch.float8_e4m3fn:
        from .fp8_sequence_parallel import fp8_gemm_rs

        result = fp8_gemm_rs(linear, x)
        if result is not None:
            return result
    if (
        fused
        and x.dtype == weight.dtype == torch.bfloat16
        and weight.ndim == 2
        and not torch.cuda.is_current_stream_capturing()
    ):
        tp = get_tp_group()
        pad = (-x.shape[0]) % tp.world_size
        if pad:
            x = torch.nn.functional.pad(x, (0, 0, 0, pad))
        output = torch.ops.symm_mem.fused_matmul_reduce_scatter(
            x.contiguous(),
            weight.t(),
            "sum",
            scatter_dim=0,
            group_name=tp.device_group.group_name,
        )
        if linear.bias is not None and not linear.skip_bias_add:
            output = output + linear.bias
        return output

    bias = linear.bias if linear.tp_rank == 0 and not linear.skip_bias_add else None
    return sp_reduce_scatter(linear.quant_method.apply(linear, x, bias=bias))


def _use_residual_sequence_parallel(vllm_config: VllmConfig) -> bool:
    """Whether dense Qwen3.5 may shard its residual stream; other setups run
    plain TP."""
    if envs.VLLM_RESIDUAL_SP_MIN_TOKENS <= 0:
        return False
    parallel_config = vllm_config.parallel_config
    compilation_config = vllm_config.compilation_config
    speculative_config = vllm_config.speculative_config
    return (
        parallel_config.tensor_parallel_size > 1
        and parallel_config.pipeline_parallel_size == 1
        and parallel_config.prefill_context_parallel_size == 1
        and parallel_config.decode_context_parallel_size == 1
        and vllm_config.model_config.hf_text_config.model_type == "qwen3_5_text"
        and vllm_config.model_config.dtype == torch.bfloat16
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
        fusion = None
        if _use_residual_sequence_parallel(vllm_config):
            # Ranks lacking SM90, symmetric memory or FP8 pipelines must also vote.
            fusion = _agree_sp_fusion(
                get_tp_group().cpu_group, _local_sp_fusion(vllm_config)
            )
        self.use_residual_sequence_parallel = fusion is not None
        self.residual_sp_fusion = fusion or CudaSPFusion()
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

    def _is_residual_sp_active(self, num_tokens: int) -> bool:
        """Decide whether this forward runs residual SP."""
        active = is_sequence_parallel_active(
            self.use_residual_sequence_parallel,
            num_tokens,
            self.residual_sp_min_tokens,
        )
        if active and is_forward_context_available():
            active = get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
        return active and not torch.cuda.is_current_stream_capturing()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.batched_xpu_utils import (
    batched_xpu_activation,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.platforms import current_platform


class BatchedXPUExperts(mk.FusedMoEExpertsModular):
    """Native Xe2 experts with fixed-capacity [E, T, K] activations."""

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int,
        num_dispatchers: int,
    ):
        super().__init__(moe_config, quant_config, max_num_tokens, num_dispatchers)
        if quant_config.is_quantized:
            raise NotImplementedError(
                "BatchedXPUExperts supports unquantized weights only"
            )
        if moe_config.in_dtype not in (torch.float16, torch.bfloat16):
            raise NotImplementedError("BatchedXPUExperts requires FP16 or BF16")
        if moe_config.intermediate_size_per_partition % 8 != 0:
            raise NotImplementedError(
                "BatchedXPUExperts requires intermediate size divisible by 8"
            )
        if moe_config.num_local_experts == 0:
            raise NotImplementedError("BatchedXPUExperts requires local experts")
        if not hasattr(torch.ops._xpu_C, "cutlass_batched_gemm_interface"):
            raise RuntimeError(
                "BatchedXPUExperts requires vllm-xpu-kernels built with "
                "cutlass_batched_gemm_interface"
            )

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.BatchedExperts

    @staticmethod
    def _supports_current_device() -> bool:
        return current_platform.is_xpu() and torch.ops._xpu_C.is_xe2_arch()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return weight_key is None and activation_key is None

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in (
            MoEActivation.SILU,
            MoEActivation.GELU,
            MoEActivation.GELU_TANH,
        )

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return (
            moe_parallel_config.pcp_size == 1
            and not moe_parallel_config.is_sequence_parallel
            and not moe_parallel_config.enable_eplb
            and moe_parallel_config.all2all_backend
            in ("naive", "allgather_reducescatter")
        )

    @staticmethod
    def _supports_shape(hidden_dim: int) -> bool:
        return hidden_dim % 8 == 0

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceDelegate()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        return (
            (local_num_experts, M, max(K, N)),
            (local_num_experts, M, self.adjust_N_for_activation(N, activation)),
            (local_num_experts, M, K),
        )

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        assert expert_tokens_meta is not None
        E, T, N, K, _ = self.moe_problem_size(hidden_states, w1, w2, topk_ids)
        intermediate_dim = self.adjust_N_for_activation(N, activation)
        gemm1 = _resize_cache(workspace13, (E, T, N))
        activated = _resize_cache(workspace2, (E, T, intermediate_dim))
        counts = expert_tokens_meta.expert_num_tokens
        torch.ops._xpu_C.cutlass_batched_gemm_interface(
            hidden_states, w1.transpose(-1, -2), self.w1_bias, gemm1, counts
        )
        batched_xpu_activation(activated, gemm1, counts, activation)
        torch.ops._xpu_C.cutlass_batched_gemm_interface(
            activated, w2.transpose(-1, -2), self.w2_bias, output, counts
        )

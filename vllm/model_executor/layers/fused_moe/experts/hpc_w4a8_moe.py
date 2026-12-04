# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import remap_topk_to_local
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kMxfp4Static,
)
from vllm.model_executor.utils import refill_derived
from vllm.platforms import current_platform
from vllm.utils.hpc import get_hpc_w4a8_ops


def prepare_hpc_w4a8_weights(
    layer: torch.nn.Module,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ops = get_hpc_w4a8_ops()
    assert ops is not None
    prepare_weights, _ = ops
    w13, w13_scale, w13_common = prepare_weights(
        w13.contiguous(), w13_scale.contiguous()
    )
    w2, w2_scale, w2_common = prepare_weights(w2.contiguous(), w2_scale.contiguous())
    refill_derived(layer, "w13_hpc_common_scale", w13_common)
    refill_derived(layer, "w2_hpc_common_scale", w2_common)
    return w13, w2, w13_scale, w2_scale


class HPCW4A8Experts(mk.FusedMoEExpertsModular):
    """Hopper MXFP4 experts with fused FP8 quantization and local top-k reduction."""

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: mk.FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        if moe_config.in_dtype != torch.bfloat16 or moe_config.has_bias:
            return False, "HPC W4A8 requires BF16 inputs and bias-free experts"
        if (
            moe_config.swiglu_alpha not in (None, 1.0)
            or moe_config.swiglu_beta not in (None, 0.0)
            or moe_config.is_fused_shared_expert_requested
        ):
            return False, "HPC W4A8 requires plain SwiGLU and separate shared experts"
        if not cls._supports_shape(moe_config.intermediate_size_per_partition):
            return False, "HPC W4A8 requires an intermediate size divisible by 256"
        experts = moe_config.num_local_experts
        if not 1 <= experts <= 512 or not 1 <= moe_config.experts_per_token <= min(
            experts, 16
        ):
            return False, "HPC W4A8 requires up to 512 local experts and top-k up to 16"
        return mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )

    @staticmethod
    def _supports_current_device() -> bool:
        return (
            current_platform.is_cuda()
            and current_platform.is_device_capability(90)
            and get_hpc_w4a8_ops() is not None
        )

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return weight_key == kMxfp4Static and activation_key == kFp8Dynamic128Sym

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_shape(hidden_dim: int) -> bool:
        return hidden_dim > 0 and hidden_dim % 256 == 0

    @staticmethod
    def _supports_parallel_config(config: FusedMoEParallelConfig) -> bool:
        return (
            config.dp_size == config.pcp_size == 1
            and not config.is_sequence_parallel
            and not config.use_passthrough_all2all
            and not config.enable_eplb
        )

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        # HPC packs weights as [E, K // 64, 8 * N].
        return w1.size(0), a1.size(0), w1.size(2) // 8, a1.size(1), topk_ids.size(1)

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
        return (0,), (0,), (M, K)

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
        workspace13: torch.Tensor | None,
        workspace2: torch.Tensor | None,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool | None,
    ) -> None:
        assert not apply_router_weight_on_input
        topk_ids = topk_ids.to(torch.int32).contiguous()
        if expert_map is not None:
            topk_ids = remap_topk_to_local(topk_ids, expert_map, out_dtype=torch.int32)

        config = self.quant_config
        assert config.w1_scale is not None and config.w2_scale is not None
        assert config.g1_alphas is not None and config.g2_alphas is not None
        ops = get_hpc_w4a8_ops()
        assert ops is not None
        _, fuse_moe = ops
        fuse_moe(
            hidden_states.contiguous(),
            w1,
            config.w1_scale,
            config.g1_alphas,
            w2,
            config.w2_scale,
            config.g2_alphas,
            topk_ids,
            topk_weights.float().contiguous(),
            output=output,
            swiglu_limit=self.activation_config.clamp_limit,
        )

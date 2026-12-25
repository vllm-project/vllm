# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.kernels.rdna3_nvfp4 import rdna3_nvfp4_support
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kNvfp4Dynamic,
    kNvfp4Static,
)

from .config import situ_config_error
from .workspace import workspace_plan


class Rdna3FlydslNvFp4Experts(mk.FusedMoEExpertsModular):
    """Packed NVFP4 gated experts with BF16 activations and GPU routing."""

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return rdna3_nvfp4_support()[0]

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in (
            MoEActivation.SILU,
            MoEActivation.GELU_TANH,
            MoEActivation.SITU,
        )

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not moe_parallel_config.use_ep

    @staticmethod
    def executed_activation_key(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> QuantKey | None:
        # The base oracle enforces strict quantization for this A16 fallback.
        return None if activation_key == kNvfp4Dynamic else activation_key

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return weight_key == kNvfp4Static and activation_key is None

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        if moe_config.in_dtype != torch.bfloat16:
            return False, "requires BF16 activations"
        if (
            moe_config.hidden_dim % 16
            or moe_config.intermediate_size_per_partition % 16
        ):
            return False, "requires complete NVFP4 groups of 16"
        if moe_config.hidden_dim * moe_config.intermediate_size_per_partition >= 2**31:
            return False, "requires signed 32-bit intra-expert indices"
        if moe_config.swiglu_alpha is not None or moe_config.swiglu_beta is not None:
            return False, "does not support custom SwiGLU parameters"
        if moe_config.activation == MoEActivation.SITU:
            reason = situ_config_error(
                moe_config.activation_situ_beta, moe_config.activation_situ_linear_beta
            )
            if reason:
                return False, reason
        return mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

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
        plan = workspace_plan(M, topk, local_num_experts, K, N // 2)
        # The output can alias the activated rows once down has consumed them.
        return *plan.shapes, (M, K)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Check both freshly loaded and restored checkpoint-order projections."""
        e = self.moe_config.num_local_experts
        h = self.moe_config.hidden_dim
        i = self.moe_config.intermediate_size_per_partition
        for name, rows, cols, scales, factors in (
            ("w13", 2 * i, h, self.w1_scale, self.g1_alphas),
            ("w2", h, i, self.w2_scale, self.g2_alphas),
        ):
            weight = getattr(layer, f"{name}_weight")
            if (
                weight.shape != (e, rows, cols // 2)
                or weight.dtype != torch.uint8
                or scales is None
                or scales.shape != (e, rows, cols // 16)
                or scales.dtype != torch.float8_e4m3fn
                or factors is None
                or factors.numel() != e
                or factors.dtype != torch.float32
            ):
                raise ValueError(
                    f"Invalid packed NVFP4 {name} weights or scales for FlyDSL"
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
        from .launch import moe_nvfp4

        assert expert_map is None
        assert self.w1_scale is not None and self.w2_scale is not None
        assert self.g1_alphas is not None and self.g2_alphas is not None
        if apply_router_weight_on_input:
            topk_weights = torch.ones_like(topk_weights)
        moe_nvfp4(
            hidden_states,
            w1,
            w2,
            self.w1_scale,
            self.w2_scale,
            self.g1_alphas.view(-1),
            self.g2_alphas.view(-1),
            topk_weights.float().contiguous(),
            topk_ids.int().contiguous(),
            output,
            workspace13,
            workspace2,
            activation=activation,
            situ_beta=self.activation_config.activation_situ_beta,
            situ_linear_beta=self.activation_config.activation_situ_linear_beta,
        )

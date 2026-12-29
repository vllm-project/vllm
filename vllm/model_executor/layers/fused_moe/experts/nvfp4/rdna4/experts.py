# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from importlib.metadata import PackageNotFoundError, version

import torch
from packaging.version import Version

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import remap_topk_to_local
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8DynamicTokenSym,
    kNvfp4Dynamic,
    kNvfp4Static,
)
from vllm.platforms import current_platform

from .common import EP_SIZES
from .schedules import SCHEDULES
from .workspace import workspace_size


class Rdna4FlydslNvFp4Experts(mk.FusedMoEExpertsModular):
    """Packed NVFP4 gated experts with dynamic per-row FP8 compute on gfx1201."""

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        if not current_platform.is_rocm():
            return False
        from vllm.platforms.rocm import on_gfx1201

        if not on_gfx1201():
            return False
        try:
            return Version(version("flydsl")) >= Version("0.5.5")
        except PackageNotFoundError:
            return False

    @property
    def expects_unquantized_inputs(self) -> bool:
        # The gate projection or the routing pass quantizes the input.
        return True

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
        pc = moe_parallel_config
        if pc.use_passthrough_all2all:
            return False
        if not pc.use_ep:
            return True
        return (
            pc.ep_size in EP_SIZES
            and not pc.enable_eplb
            and not pc.is_sequence_parallel
            and pc.pcp_size == 1
            and (not pc.use_all2all_kernels or pc.use_ag_rs_all2all_kernels)
        )

    @staticmethod
    def executed_activation_key(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> QuantKey | None:
        # Expose the change in activation precision to the strict scheme check.
        if weight_key == kNvfp4Static and activation_key == kNvfp4Dynamic:
            return kFp8DynamicTokenSym
        return activation_key

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return weight_key == kNvfp4Static and activation_key == kFp8DynamicTokenSym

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
            moe_config.use_ep
            and moe_config.num_local_experts * moe_config.ep_size
            != moe_config.num_experts
        ):
            return False, "requires evenly partitioned expert banks"
        geometry = (
            moe_config.hidden_dim,
            moe_config.intermediate_size_per_partition,
            moe_config.num_experts
            if moe_config.use_ep
            else moe_config.num_local_experts,
            moe_config.experts_per_token,
        )
        if geometry not in SCHEDULES:
            return False, f"no RDNA 4 NVFP4 schedule for (H, I, E, top_k)={geometry}"
        if (
            moe_config.swiglu_alpha is not None
            or moe_config.swiglu_beta is not None
            or moe_config.swiglu_limit is not None
        ):
            return False, "does not support custom SwiGLU parameters"
        if moe_config.activation == MoEActivation.SITU:
            beta = moe_config.activation_situ_beta
            linear_beta = moe_config.activation_situ_linear_beta
            if beta is None or not math.isfinite(beta) or beta <= 0:
                return False, "SiTU requires a positive finite activation_situ_beta"
            if linear_beta is not None and not math.isfinite(linear_beta):
                return False, "SiTU requires a finite activation_situ_linear_beta"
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
        geometry = (K, N // 2, local_num_experts, topk)
        # Output aliases the first modular workspace. Keep all scratch in
        # the second one so the last down producer can write output in place.
        return (0,), (workspace_size(M, geometry),), (M, K)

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
                or not weight.is_contiguous()
                or scales is None
                or scales.shape != (e, rows, cols // 16)
                or scales.dtype != torch.float8_e4m3fn
                or not scales.is_contiguous()
                or factors is None
                or not factors.is_contiguous()
                or factors.numel() != e
                or factors.dtype != torch.float32
            ):
                raise ValueError(
                    f"Invalid packed NVFP4 {name} weights or scales for FlyDSL"
                )

        if layer.w13_weight.is_cuda:
            from .launch import warmup

            warmup.register_warmup(
                geometry=(h, i, e, self.moe_config.experts_per_token),
                activation=self._activation_key(self.moe_config.activation),
                device_id=layer.w13_weight.device.index,
                # All-gather dispatch concatenates the DP ranks' token batches.
                max_tokens=self.moe_config.max_num_tokens * self.moe_config.dp_size,
            )

    def _activation_key(self, activation: MoEActivation) -> tuple[str, float, float]:
        return (
            activation.value,
            float(self.activation_config.activation_situ_beta or 0),
            float(self.activation_config.activation_situ_linear_beta or 0),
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

        if self.moe_config.use_ep:
            if expert_map is None or expert_map.numel() != global_num_experts:
                raise ValueError("Expected a global-to-local expert map for EP")
            # The shared remapper handles negative sentinels but assumes every
            # nonnegative ID is a valid index into the global expert map.
            valid_ids = torch.where(topk_ids < global_num_experts, topk_ids, -1)
            topk_ids = remap_topk_to_local(
                valid_ids.contiguous(), expert_map, out_dtype=torch.int32
            )
        else:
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
            workspace2,
            self._activation_key(activation),
        )

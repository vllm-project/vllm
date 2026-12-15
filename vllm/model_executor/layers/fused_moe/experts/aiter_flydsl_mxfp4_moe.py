# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 SiTU MoE via AITER's FlyDSL grouped GEMM (gfx1250). Routes through
`aiter.fused_moe` with gate/up-interleaved w13; weights are preshuffled in
`convert_weight_to_mxfp4_moe_kernel_format`.
"""

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterExperts,
    AiterQuantType,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Dynamic,
    kMxfp4Static,
    kMxfp8Dynamic,
)


class AiterFlydslMxfp4Experts(AiterExperts):
    """gfx1250 FlyDSL MoE with BF16 inputs and MXFP4 weights.

    AITER quantizes activations to the dtype the selected
    `AITER_FLYDSL_MXFP4_*` backend pins (`q_dtype_a`), MXFP8 or MXFP4.
    """

    @staticmethod
    def prepare_mxfp4_weights(
        layer: torch.nn.Module,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        activation_key: QuantKey | None,
    ) -> mk.Mxfp4MoEWeights:
        from aiter.ops.shuffle import (
            interleave_gate_up_rows,
            moe_shuffle_scale,
            moe_shuffle_weight,
        )

        num_experts = w13_weight.shape[0]
        fp4_dtype = torch.float4_e2m1fn_x2
        e8m0_dtype = torch.float8_e8m0fnu

        w13_raw = w13_weight.data.view(fp4_dtype)
        w2_raw = w2_weight.data.view(fp4_dtype)
        w13_scale_raw = w13_weight_scale.data.view(e8m0_dtype)
        w2_scale_raw = w2_weight_scale.data.view(e8m0_dtype)
        w13_scale_raw = w13_scale_raw.view(-1, w13_scale_raw.shape[-1])
        w2_scale_raw = w2_scale_raw.view(-1, w2_scale_raw.shape[-1])

        # gfx1250 FlyDSL only accepts gate/up-interleaved w13; must match
        # this class's gate_mode.
        w13 = moe_shuffle_weight(
            w13_raw, num_experts, is_guinterleave=True, gate_up=True
        )
        w2 = moe_shuffle_weight(
            w2_raw, num_experts, is_guinterleave=False, gate_up=False
        )
        w13_scale = moe_shuffle_scale(
            w13_scale_raw, num_experts, is_guinterleave=True, gate_up=True
        )
        w2_scale = moe_shuffle_scale(
            w2_scale_raw, num_experts, is_guinterleave=False, gate_up=False
        )
        w13.is_shuffled = True
        w2.is_shuffled = True

        if w13_bias is not None:
            w13_bias = interleave_gate_up_rows(w13_bias.data.to(torch.float32))
        if w2_bias is not None:
            w2_bias = w2_bias.data.to(torch.float32)

        return (w13, w2, w13_scale, w2_scale, w13_bias, w2_bias)

    @staticmethod
    def _supports_expert_bias() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        if weight_key != kMxfp4Static or activation_key not in (
            kMxfp4Dynamic,
            kMxfp8Dynamic,
        ):
            return False
        from vllm.platforms.rocm import on_gfx1250

        return on_gfx1250()

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SITU

    @staticmethod
    def is_supported_config(
        cls, moe_config, weight_key, activation_key, activation_format
    ):
        is_supported, reason = super().is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )
        # On gfx1250, AITER ignores the SiTUv2 dtype env and only computes with
        # MXFP4 or MXFP8 activations (AITER_FORCE_A8W4 or the pinned backend).
        # Reject an explicit a16w4 rather than silently running another dtype.
        if is_supported and rocm_aiter_ops.get_fused_moe_situv2_activation() == (
            "a16w4"
        ):
            return False, (
                "gfx1250 FlyDSL SiTU MoE has no BF16-activation (a16w4) kernel; "
                "got VLLM_ROCM_USE_AITER_MOE_SITUV2=a16w4. Use "
                "--moe-backend aiter_flydsl_mxfp4_mxfp8 / aiter_flydsl_mxfp4_mxfp4 "
                "or AITER_FORCE_A8W4 to choose the activation dtype."
            )
        return is_supported, reason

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
    ):
        from aiter.ops.flydsl.moe_common import GateMode

        activation_method = rocm_aiter_ops.get_aiter_activation_type("situ")
        if activation_method is None:
            raise ValueError("AITER does not support activation: situ")
        moe_config = self.moe_config
        quant_config = self.quant_config
        assert moe_config.hidden_dim_unpadded is not None
        assert moe_config.intermediate_size_per_partition_unpadded is not None
        assert hidden_states.dtype == torch.bfloat16, (
            f"FlyDSL MXFP4 MoE expects BF16 activations, got {hidden_states.dtype}"
        )
        hidden_size = hidden_states.shape[1]
        # SiTU's FlyDSL kernel pads per gate/up half, so pads stay unrounded.
        intermediate_pad = (
            moe_config.intermediate_size_per_partition
            - moe_config.intermediate_size_per_partition_unpadded
            if moe_config.intermediate_pad is None
            else moe_config.intermediate_pad
        )

        result = rocm_aiter_ops.fused_moe(
            hidden_states,
            w1,
            w2,
            topk_weights.to(torch.float32),
            topk_ids.to(torch.int32),
            # RoutedExperts hands AITER experts the 0/1 expert_mask here.
            expert_mask=expert_map,
            quant_method=AiterQuantType.BLOCK_1X32.value,
            activation_method=activation_method,
            w1_scale=quant_config.w1_scale,
            w2_scale=quant_config.w2_scale,
            a1_scale=quant_config.a1_scale if a1q_scale is None else a1q_scale,
            a2_scale=quant_config.a2_scale,
            doweight_stage1=apply_router_weight_on_input,
            num_local_tokens=(
                expert_tokens_meta.expert_num_tokens
                if expert_tokens_meta is not None
                else None
            ),
            output_dtype=output.dtype,
            hidden_pad=hidden_size - moe_config.hidden_dim_unpadded,
            intermediate_pad=intermediate_pad,
            # gfx1250 FlyDSL only accepts gate/up-interleaved w13, matching the
            # shuffle in prepare_mxfp4_weights.
            gate_mode=GateMode.INTERLEAVE.value,
            bias1=quant_config.w1_bias,
            bias2=quant_config.w2_bias,
            moe_sorting_dispatch_policy=rocm_aiter_ops.get_moe_dispatch_policy(),
            swiglu_limit=(
                0.0
                if moe_config.swiglu_limit is None
                else float(moe_config.swiglu_limit)
            ),
            beta=moe_config.activation_situ_beta,
            linear_beta=moe_config.activation_situ_linear_beta,
            q_dtype_a=self.q_dtype_a,
        )
        # avoid redundant copy when output is a view of the result
        if (
            output.shape == result.shape
            and output.dtype == result.dtype
            and output.device == result.device
            and output.is_contiguous()
            and result.is_contiguous()
            and output._base is None
        ):
            output.set_(result)
        else:
            output.copy_(result)

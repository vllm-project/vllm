# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local block-FP8 experts with one GEMM2 row per route."""

from functools import partial
from typing import NamedTuple

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.fused_moe import (
    _prepare_expert_assignment,
    _weights_host_resident,
    invoke_fused_moe_triton_kernel,
    try_get_optimal_moe_config,
)
from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input
from vllm.platforms import current_platform
from vllm.triton_utils import tl
from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used


class RouteMajorMoEOutput(NamedTuple):
    rows: torch.Tensor
    weights: torch.Tensor
    expert_ids: torch.Tensor
    shared: torch.Tensor


class RouteMajorExperts:
    # TODO(wentao): try to use cutedsl for further optimization
    """Run up/down GEMMs without materializing a route-to-row table."""

    def __init__(self, routed, kernel):
        self.w13, self.w2 = routed.w13_weight, routed.w2_weight
        self.prepare = kernel.prepare_finalize
        self.experts = kernel.fused_experts
        self.activation = routed.activation
        self.fused_activation = (
            self.activation == MoEActivation.SILU
            and self.experts.activation_config.clamp_limit is None
            and not is_deep_gemm_e8m0_used()
        )

    def __call__(self, x, weights, ids, aux_stream: torch.cuda.Stream):
        experts = self.experts
        quant = experts.quant_config
        w13, w2 = self.w13, self.w2
        m, top_k = ids.shape
        num_experts, up_width, hidden = w13.shape
        a1, a1_scale, _, _, _ = self.prepare.prepare(
            x,
            weights,
            ids,
            num_experts,
            expert_map=None,
            apply_router_weight_on_input=False,
            quant_config=quant,
        )
        config = try_get_optimal_moe_config(
            w13.shape,
            w2.shape,
            top_k,
            quant.config_name(a1.dtype),
            m,
            block_shape=quant.block_shape,
        )
        sorted_ids, expert_ids, padded = _prepare_expert_assignment(
            ids,
            config,
            m,
            top_k,
            num_experts,
            expert_map=None,
            block_shape=quant.block_shape,
            weights_host_resident=_weights_host_resident(w13, w2),
        )
        gemm = partial(
            invoke_fused_moe_triton_kernel,
            sorted_token_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_post_padded=padded,
            mul_routed_weight=False,
            config=config,
            compute_type=tl.bfloat16,
            use_fp8_w8a8=True,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=quant.per_act_token_quant,
            per_out_ch_quant=quant.per_out_ch_quant,
            block_shape=quant.block_shape,
        )
        torch.cuda.current_stream().wait_stream(aux_stream)
        gate_up = x.new_empty((m, top_k, up_width))
        gemm(
            a1,
            w13,
            gate_up,
            a1_scale,
            experts.w1_scale,
            None,
            top_k=top_k,
            B_bias=experts.w1_bias,
        )
        activation_input = gate_up.view(m * top_k, up_width)
        if self.fused_activation:
            a2, a2_scale = ops.silu_and_mul_per_block_quant(
                activation_input,
                group_size=128,
                quant_dtype=current_platform.fp8_dtype(),
            )
        else:
            activated = x.new_empty((m * top_k, w2.shape[-1]))
            experts.activation(self.activation, activated, activation_input)
            a2, a2_scale = moe_kernel_quantize_input(
                activated,
                experts.a2_scale,
                quant.quant_dtype,
                quant.per_act_token_quant,
                quant.block_shape,
            )
        rows = x.new_empty((m, top_k, hidden))
        gemm(
            a2,
            w2,
            rows,
            a2_scale,
            experts.w2_scale,
            weights,
            top_k=1,
            B_bias=experts.w2_bias,
        )
        return rows

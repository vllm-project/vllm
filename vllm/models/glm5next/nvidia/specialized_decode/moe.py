# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block-FP8 MoE stages with finalize fused into the decode boundary."""

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.moe_output import (
    MoEOutput,
    UnfinalizedMoEOutput,
)
from vllm.models.deepseek_v32.nvidia.glm53_decode.fp8 import DecodeWeights
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

from .shared_expert import GROUP, block_scales, uses_ue8m0_activation

logger = init_logger(__name__)


def build_moe(layers):
    """Return None on platforms using the mega MoE builder."""
    if not current_platform.is_device_capability_family(90):
        return None
    stages = {}
    for layer in layers:
        if layer._mlp_is_moe:
            run = _build_layer(layer.mlp)
            if run is not None:
                stages[layer.layer_idx] = run
    logger.info("Specialized decode prepares CuTe MoE on %d Hopper layers", len(stages))
    return stages


def _weights_supported(w, s, shape):
    return (
        w.dtype == torch.float8_e4m3fn and w.shape == shape and w.is_contiguous()
        and s is not None and s.dtype == torch.float32 and s.is_contiguous()
        and s.shape == (*shape[:-2], shape[-2] // GROUP, shape[-1] // GROUP)
    )  # fmt: skip


def _build_layer(moe):
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts

    from .cutedsl.hopper_grouped_moe import HIDDEN, INTER, GroupedExperts

    routed = moe.experts.routed_experts
    kernel = routed.quant_method.moe_kernel
    shared = moe.shared_experts
    # GroupedExperts reads the native block-FP8 weight layout used by TritonExperts.
    if (
        kernel is None
        or type(kernel.fused_experts) is not TritonExperts
        or not kernel.supports_deferred_moe_finalize()
        or routed.apply_router_weight_on_input
        or routed.expert_map is not None
        or routed.activation != MoEActivation.SILU
        or shared is None
    ):
        return None
    stock = kernel.fused_experts
    quant = stock.quant_config
    w13, w2 = routed.w13_weight, routed.w2_weight
    s13, s2 = quant.w1_scale, quant.w2_scale
    experts, top_k = stock.moe_config.num_experts, stock.moe_config.experts_per_token
    limit = stock.activation_config.clamp_limit
    if (
        not quant.use_fp8_w8a8
        or quant.block_shape != [GROUP, GROUP]
        or quant.w1_bias is not None
        or quant.w2_bias is not None
        or limit is None
        or shared.swiglu_limit != limit
        or not _weights_supported(w13, s13, (experts, 2 * INTER, HIDDEN))
        or not _weights_supported(w2, s2, (experts, HIDDEN, INTER))
    ):
        return None

    gate, down = shared.gate_up_proj, shared.down_proj
    shared_weights = []
    for proj, shape in ((gate, (2 * INTER, HIDDEN)), (down, (HIDDEN, INTER))):
        w, s = proj.weight, getattr(proj, "weight_scale_inv", None)
        if s is None or w.shape != shape or w.dtype != torch.float8_e4m3fn:
            return None
        if s.dtype == torch.int32 and s.shape == (shape[0], shape[1] // (4 * GROUP)):
            s = block_scales(s, *shape)
        s = s.contiguous()
        if not _weights_supported(w, s, shape):
            return None
        shared_weights.extend((w, s))

    ue8m0 = is_deep_gemm_e8m0_used()
    small, large = (uses_ue8m0_activation(gate, m) for m in (1, 32))
    if small != uses_ue8m0_activation(down) or large != uses_ue8m0_activation(down, 32):
        return None
    grouped = GroupedExperts(
        (w13, s13, w2, s2), shared_weights, top_k, limit, ue8m0, small, large
    )
    shared.decode_weights = DecodeWeights(
        (gate.weight_scale_inv, shared_weights[1]),
        (down.weight_scale_inv, shared_weights[3]),
    )

    def run(x, router):
        if not x.is_contiguous():
            return None
        weights, ids = moe.experts.router.select_experts(
            hidden_states=x,
            router_logits=router(moe, x),
            topk_indices_dtype=routed.quant_method.topk_indices_dtype,
        )
        if ids.dtype != torch.int32 or not ids.is_contiguous():
            return None
        rows, route_order, shared_out = grouped(x, ids)
        output = UnfinalizedMoEOutput(rows, weights, route_order, route_major=True)
        return MoEOutput(routed=output, shared_output=shared_out)

    return run

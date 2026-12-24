# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused layer boundaries of GLM-5.4's specialized decode.

At TP and few-token steps, a MoE layer leaves its routes unfinalized and the
next layer's input boundary sums them with the shared output as it publishes
them into a Lamport mailbox; one kernel then all-reduces, adds the residual,
RMS-normalizes and quantizes the rows for the next linear (`all_reduce_norm`).
Into a MoE, the attention's output takes the same kernel, which also writes
the MoE's input quantizations: MXFP8 for the routed experts and DeepGEMM's FP8
for the shared expert.
"""

from typing import Any, cast

import torch

from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.experts.trtllm_fp8_moe import (
    TrtLlmFp8ExpertsMonolithic,
)
from vllm.model_executor.layers.fused_moe.moe_output import (
    MoEOutput,
    UnfinalizedMoEOutput,
    convert_flashinfer_moe_output,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MoE
from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm
from vllm.models.glm_loop.common.ops.kernels import _side_stream, finalize_routes
from vllm.platforms import current_platform

from ..attention import _apply_prequantized, _prequantized_kernel
from ..ops import gemv, mega_moe_mx, router_gate, silu_quant
from .all_reduce_norm import AllReduceNorm, Region, create_all_reduce_norm
from .config import DecodeConfig

logger = init_logger(__name__)

# The model's boundaries, once built; None runs the stock decode.
_active: list["Boundaries | None"] = [None]
# The boundary a MoE call may leave its routes open for, set by the decoder
# layer around its MoE call when the next layer's input is a fused boundary.
_deferring: list[AllReduceNorm | None] = [None]
# `(x, mx codes, mx scales, fp8 codes, packed scales)`: a MoE input quantized
# by the boundary that produced it, taken by the next MoE call on `x`.
_quantized: list[tuple[torch.Tensor, ...] | None] = [None]


class Boundaries:
    """The model's `AllReduceNorm`, built collectively on the first forward
    outside graph capture (the profile run, which every TP rank runs). If any
    rank cannot build it, every rank keeps the stock decode."""

    def __init__(self, config: Any, decode: DecodeConfig) -> None:
        self.config, self.decode = config, decode
        self.built = False
        self.instance: AllReduceNorm | None = None

    def build(self) -> None:
        if self.built or torch.cuda.is_current_stream_capturing():
            return
        self.built = True
        if get_tensor_model_parallel_world_size() > 1:
            self.instance = create_all_reduce_norm(
                hidden_size=self.config.hidden_size,
                max_num_tokens=self.decode.boundary_max_tokens,
                top_k=self.config.num_experts_per_tok,
                eps=self.config.rms_norm_eps,
                device=torch.device(
                    current_platform.device_type,
                    torch.accelerator.current_device_index(),
                ),
            )
        if self.instance is None and self.decode.required:
            raise RuntimeError(
                "decode_backend=latency_specialized: the fused all-reduce + "
                "RMSNorm boundary needs NVLink multicast on every TP rank"
            )
        _active[0] = self if self.instance is not None else None
        if self.instance is not None:
            logger.info(
                "GLM Loop specialized decode: fused all-reduce + RMSNorm "
                "boundaries up to %d tokens",
                self.decode.boundary_max_tokens,
            )


def active() -> AllReduceNorm | None:
    boundaries = _active[0]
    return boundaries.instance if boundaries is not None else None


def layer_input(
    hidden_states: torch.Tensor | MoEOutput, residual: torch.Tensor, norm: RMSNorm
) -> tuple[torch.Tensor, torch.Tensor]:
    """The layer's input all-reduce + residual add + RMSNorm. A MoE output
    left unfinalized goes through the Lamport kernels, which also quantize the
    normalized rows for the attention's first linear."""
    if not isinstance(hidden_states, MoEOutput):
        return fused_allreduce_rms_norm(hidden_states, residual, norm)
    instance = active()
    assert instance is not None
    normed, residual, codes, scales = instance(
        hidden_states, residual, norm.weight, quant=True
    )
    gemv.set_prequantized(normed, codes, scales)
    return normed, residual


def region_input(
    hidden_states: torch.Tensor | MoEOutput,
    residual: torch.Tensor,
    norm: RMSNorm,
    betas: torch.Tensor,
    cycle_input: torch.Tensor | None,
    beta: torch.Tensor | None,
    gate: torch.nn.Linear | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """The all-reduce, a loop-region entry and the next layer's input RMSNorm
    as one boundary: with `beta`, the cycle `cycle_input` started is
    committed; with `gate`, the next cycle starts. `betas` is `[2, capacity]`
    BF16 scratch, the next cycle's beta written to row 1. Returns the
    residual stream, its normalized rows (quantized for the next linear), the
    new cycle's input and beta."""
    instance = active()
    assert instance is not None
    tokens = residual.shape[0]
    if beta is not None and beta.data_ptr() != betas[0].data_ptr():
        betas[0, :tokens].copy_(beta.view(-1))
    cycle_output = torch.empty_like(residual) if gate is not None else None
    normed, stream, codes, scales = instance(
        hidden_states,
        residual,
        norm.weight,
        quant=True,
        region=Region(
            betas,
            cycle_input=cycle_input if beta is not None else None,
            gate_weight=gate.weight if gate is not None else None,
            gate_bias=gate.bias if gate is not None else None,
            cycle_output=cycle_output,
        ),
    )
    gemv.set_prequantized(normed, codes, scales)
    next_beta = betas[1, :tokens, None] if gate is not None else None
    return stream, normed, cycle_output, next_beta


def final_norm(
    hidden_states: torch.Tensor | MoEOutput, residual: torch.Tensor, norm: RMSNorm
) -> torch.Tensor:
    """The model's last all-reduce + residual add + RMSNorm."""
    if not isinstance(hidden_states, MoEOutput):
        return fused_allreduce_rms_norm(hidden_states, residual, norm)[0]
    instance = active()
    assert instance is not None
    return instance(hidden_states, residual, norm.weight)[0]


def publish_attention_output(layer: Any, tokens: int) -> None:
    """Let the attention's `o_proj` multicast its rows into the boundary
    `attention_output` will run, in place of the publish kernel."""
    instance = active()
    if (
        instance is not None
        and isinstance(layer.mlp, DeepseekV2MoE)
        and instance.supports(tokens)
        and layer.post_attention_layernorm.variance_epsilon == instance.eps
    ):
        gemv.publish_next(
            layer.self_attn.o_proj, instance.mailbox(), instance.published
        )


def attention_output(
    layer: Any, hidden_states: torch.Tensor, residual: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The attention's all-reduce + residual add + RMSNorm. Into a MoE, the
    Lamport kernels also quantize the normalized rows as the MoE takes them."""
    norm = layer.post_attention_layernorm
    gemv.publish_next(None)
    instance = active()
    if (
        instance is None
        or not isinstance(layer.mlp, DeepseekV2MoE)
        or not instance.supports(hidden_states.shape[0])
        or norm.variance_epsilon != instance.eps
    ):
        return fused_allreduce_rms_norm(hidden_states, residual, norm)
    normed, residual, codes, scales, mx_codes, mx_scales = instance(
        hidden_states, residual, norm.weight, quant=True, mx=True
    )
    _quantized[0] = (normed, mx_codes, mx_scales, codes, scales)
    return normed, residual


def run_mlp(layer: Any, hidden_states: torch.Tensor) -> torch.Tensor | MoEOutput:
    """`layer.mlp(hidden_states)`, its routes left open when the next layer's
    input is a fused boundary that sums them as it publishes."""
    instance = active()
    next_norm = getattr(layer, "_glm_loop_next_norm", None) or getattr(
        layer, "_glm_loop_region_norm", None
    )
    if (
        instance is None
        or next_norm is None
        or next_norm.variance_epsilon != (instance.eps)
    ):
        return layer.mlp(hidden_states)
    _deferring[0] = instance
    try:
        return layer.mlp(hidden_states)
    finally:
        _deferring[0] = None


class _MxDeferred:
    """TRTLLM-Gen MXFP8 routed experts as the stock monolithic call runs them
    (same quantization, routing and tactic), stopping before the top-k
    finalize, with the shared expert beside them on a side stream. At 1-32
    tokens `MegaMx` runs them as one kernel with the same numerics."""

    def __init__(
        self, moe: DeepseekV2MoE, impl: Any, fused: TrtLlmFp8ExpertsMonolithic
    ):
        self.moe, self.impl, self.fused = moe, impl, fused
        self.routed = moe.experts.routed_experts
        shared = moe.shared_experts
        assert shared is not None
        self.gate_up_kernel = _prequantized_kernel(shared.gate_up_proj)
        self.down_kernel = _prequantized_kernel(shared.down_proj)
        self.mega = self._build_mega()
        # The gate kernel whose dependents launch at entry: only ahead of
        # `MegaMx`, whose prologue reads nothing of the step.
        self.early_gate = False
        if self.mega is not None:
            self.mega.warmup()
            gate = moe.gate
            probe = torch.empty(
                1, gate.weight.shape[1], dtype=torch.bfloat16, device=gate.weight.device
            )
            if router_gate.supported(gate, probe):
                router_gate.warmup(gate)
                self.early_gate = True
                logger.info_once(
                    "GLM Loop specialized decode: early-launch router gate"
                )

    def process_weights_after_loading(self) -> None:
        if self.mega is not None:
            self.mega.process_weights_after_loading()

    def _build_mega(self) -> "mega_moe_mx.MegaMx | None":
        routed, fused = self.routed, self.fused
        quant = fused.quant_config
        if not (
            fused.routing_method_type == RoutingMethodType.DeepSeekV3
            and routed.activation == MoEActivation.SILU
            and (routed.num_expert_group or 1) == 1
            and (routed.topk_group or 1) == 1
            and routed.e_score_correction_bias is not None
            and fused.gemm1_alpha is None
            and fused.gemm1_beta is None
            and fused.gemm1_clamp_limit is None
            and routed.global_num_experts == fused.local_num_experts
            and quant.w1_scale is not None
            and quant.w2_scale is not None
            and mega_moe_mx.supported(
                routed.w13_weight,
                quant.w1_scale,
                routed.w2_weight,
                quant.w2_scale,
                fused.topk,
            )
        ):
            return None
        logger.info_once("GLM Loop specialized decode: one-kernel MoE at 1-32 tokens")
        return mega_moe_mx.MegaMx(
            routed.w13_weight,
            quant.w1_scale,
            routed.w2_weight,
            quant.w2_scale,
            routed.e_score_correction_bias,
            scale=routed.routed_scaling_factor,
        )

    @staticmethod
    def build(moe: DeepseekV2MoE) -> "_MxDeferred | None":
        routed = moe.experts.routed_experts
        impl = getattr(getattr(routed.quant_method, "moe_kernel", None), "impl", None)
        fused = getattr(impl, "fused_experts", None)
        if (
            moe.shared_experts is None
            or moe.is_sequence_parallel
            or moe.experts.gate is None
            or not isinstance(fused, TrtLlmFp8ExpertsMonolithic)
            or fused.quant_config.block_shape != [1, 32]
            or routed.expert_map is not None
            or routed.apply_router_weight_on_input
            or getattr(routed, "routing_sink", None) is not None
        ):
            return None
        return _MxDeferred(moe, impl, fused)

    def _shared(self, x: torch.Tensor, codes, scales) -> torch.Tensor:
        shared = self.moe.shared_experts
        assert shared is not None
        if codes is None or self.gate_up_kernel is None:
            return shared(x)
        gate_up = gemv.prequant_linear(
            shared.gate_up_proj, self.gate_up_kernel, codes, scales
        )
        if self.down_kernel is None or not silu_quant.supported(gate_up):
            return shared.down_proj(shared.act_fn(gate_up))[0]
        # SiluAndMul and the down projection's input quant in one kernel.
        return _apply_prequantized(
            shared.down_proj, self.down_kernel, *silu_quant.silu_quant(gate_up)
        )

    def __call__(
        self,
        x: torch.Tensor,
        quantized: tuple[torch.Tensor, ...] | None = None,
        defer: bool = True,
    ) -> torch.Tensor | MoEOutput:
        """The MoE output of `x`: the routes left open (`defer`) or summed
        with the shared output. `quantized` is `x`'s MXFP8 codes and scales
        and DeepGEMM FP8 codes and packed scales, if a boundary made them."""
        import flashinfer

        moe, routed, fused = self.moe, self.routed, self.fused
        codes = scales = None
        if quantized is not None:
            a1q, a1q_scale, codes, scales = quantized
        main = torch.cuda.current_stream()
        side = _side_stream(x.device)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            shared = self._shared(x, codes, scales)
        tokens = x.shape[0]
        if (
            self.mega is not None
            and self.early_gate
            and tokens <= self.mega.MAX_TOKENS
            and router_gate.supported(moe.gate, x)
        ):
            logits = router_gate.logits(moe.gate, x)
        else:
            logits, _ = moe.gate(x)
        if (
            self.mega is not None
            and 1 <= tokens <= self.mega.MAX_TOKENS
            and logits.dtype == torch.float32
        ):
            if quantized is None:
                a1q, a1q_scale = mxfp8_e4m3_quantize(x, False, 0)
            rows, weights, permute, _ = self.mega(
                a1q, a1q_scale.view(torch.uint8).view(tokens, -1), logits
            )
            main.wait_stream(side)
            shared.record_stream(main)
            if not defer:
                return finalize_routes(rows, permute, weights, shared, stock_order=True)
            return MoEOutput(
                routed=UnfinalizedMoEOutput(
                    gemm2_permuted=rows,
                    expert_weights=weights,
                    expanded_idx_to_permuted_idx=permute,
                    route_major=True,
                ),
                shared_output=shared,
            )
        if quantized is None:
            a1q, a1q_scale, logits = self.impl.prepare_finalize.prepare(
                x,
                router_logits=logits,
                quant_config=fused.quant_config,
                defer_input_quant=fused.expects_unquantized_inputs,
            )
        kwargs = fused._block_scale_kwargs(
            a1q, routed.w13_weight, routed.w2_weight, routed.activation, a1q_scale
        )
        kwargs.update(
            routing_logits=logits,
            routing_bias=routed.e_score_correction_bias,
            num_experts=routed.global_num_experts,
            top_k=fused.topk,
            n_group=routed.num_expert_group or None,
            topk_group=routed.topk_group or None,
            routed_scaling_factor=routed.routed_scaling_factor,
            routing_method_type=fused.routing_method_type,
            do_finalize=not defer,
            # Unused unfinalized, but the autotuner keys tactics on its shape:
            # with it the call takes the stock call's tuned tactic.
            output=torch.empty_like(x),
        )
        result = flashinfer.fused_moe.trtllm_fp8_block_scale_moe(**kwargs)
        out = convert_flashinfer_moe_output(
            result,
            do_finalize=not defer,
            num_tokens=x.shape[0],
            top_k=fused.topk,
            finalized_output=None if defer else kwargs["output"],
        )
        main.wait_stream(side)
        shared.record_stream(main)
        if not defer:
            assert isinstance(out, torch.Tensor)
            return out + shared
        return MoEOutput(routed=out, shared_output=shared)


def install_moe(moe: DeepseekV2MoE) -> None:
    """Let `moe` leave its routes open for a fused boundary (`run_mlp`) and
    take its input as a boundary quantized it (`attention_output`); every
    other call takes its existing forward."""
    inner = moe.forward
    slot = gemv.add_plan(moe, lambda: _MxDeferred.build(moe))
    if moe.shared_experts is not None:
        gemv.use(moe.shared_experts.gate_up_proj, "prequant")

    def forward(
        hidden_states: torch.Tensor, already_sequence_parallel: bool = False
    ) -> torch.Tensor | MoEOutput:
        plan = slot.plan
        boundary = _deferring[0]
        quantized, _quantized[0] = _quantized[0], None
        if quantized is not None and quantized[0] is not hidden_states:
            quantized = None
        if plan is not None:
            defer = boundary is not None and boundary.supports(hidden_states.shape[0])
            if defer or quantized is not None:
                return plan(
                    hidden_states.contiguous(),
                    quantized[1:] if quantized is not None else None,
                    defer,
                )
        return inner(hidden_states, already_sequence_parallel)

    cast(Any, moe).forward = forward

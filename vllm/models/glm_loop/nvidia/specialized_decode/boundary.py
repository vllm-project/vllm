# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused layer boundaries of GLM-5.4's specialized decode.

At TP and few-token steps, a MoE layer leaves its routes unfinalized and the
next layer's input boundary sums them with the shared output as it publishes
them into a Lamport mailbox; one kernel then all-reduces, adds the residual,
RMS-normalizes and quantizes the rows for the next linear (`all_reduce_norm`).
Into a MoE, the attention's output takes the same kernel, which also writes
the MoE's input quantizations: MXFP8 for the routed experts and DeepGEMM's FP8
for the shared expert, or NVFP4 for NVFP4 routed experts.
"""

from typing import Any, cast

import torch

from vllm.config import get_current_vllm_config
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
from ..ops import (
    gemv,
    ll_mxfp8,
    mega_moe_mx,
    mega_moe_nv,
    router_gate,
    silu_quant,
)
from . import ll_moe_mxfp8, ll_moe_nvfp4, small_m_moe, sparse_mla
from .all_reduce_norm import (
    AllReduceNorm,
    MoEPartials,
    Region,
    create_all_reduce_norm,
)
from .config import DecodeConfig, decode_opt, max_rows, pdl_audit_enabled

logger = init_logger(__name__)

# The model's boundaries, once built; None runs the stock decode.
_active: list["Boundaries | None"] = [None]
# The boundary a MoE call may leave its routes open for, set by the decoder
# layer around its MoE call when the next layer's input is a fused boundary.
_deferring: list[AllReduceNorm | None] = [None]
# `(x, mx codes, mx scales, fp8 codes, packed scales)`: a MoE input quantized
# by the boundary that produced it, taken by the next MoE call on `x`.
_quantized: list[tuple[torch.Tensor, ...] | None] = [None]
# `DecodeConfig.o_proj_publish_rows`: the most rows o_proj publishes itself.
_publish_rows: list[int | None] = [None]
# `(x, NVFP4 codes, E4M3 scales)`: the low-latency NVFP4 MoE's input as the
# boundary quantized it (`attention_output`), taken by its next call on `x`.
_nvfp4_input: list[tuple[torch.Tensor, ...] | None] = [None]
# Rows the TP4 one-kernel NVFP4 MoE (`_NvDeferred`) runs at
# (`config.max_rows("mega_moe_nv")`).
_NV_ROWS: list[int] = [mega_moe_nv.MegaNv.SERVE_TOKENS]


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
                partials=small_m_moe.LAMPORT_PLAIN[0],
                nvfp4=ll_moe_nvfp4.ENABLED[0],
                two_shot_rows=self.decode.two_shot_rows,
                mx_trigger_at_entry=self.decode.pdl_audit,
            )
        if self.instance is None and self.decode.required:
            raise RuntimeError(
                "decode_backend=latency_specialized: the fused all-reduce + "
                "RMSNorm boundary needs NVLink multicast on every TP rank"
            )
        _active[0] = self if self.instance is not None else None
        _publish_rows[0] = self.decode.o_proj_publish_rows
        if self.instance is not None:
            # Before any capture: the o_proj GEMMs that publish into it.
            gemv.prepare_publish(self.instance.mailbox())
            logger.info(
                "GLM Loop specialized decode: fused all-reduce + RMSNorm "
                "boundaries up to %d tokens",
                self.decode.boundary_max_tokens,
            )


def active() -> AllReduceNorm | None:
    boundaries = _active[0]
    return boundaries.instance if boundaries is not None else None


def attention_input(
    instance: AllReduceNorm,
    hidden_states: Any,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    region: Region | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`instance`'s boundary into an attention, on the current stream, its
    normalized rows quantized for the attention's first linear (`fused_qkv_a`)
    and handed to it: as the low-latency GEMM's MXFP8 operand
    (`ll_mxfp8.MX_INPUTS`), else DeepGEMM's FP8. Returns the normalized rows
    and the residual stream."""
    # Only where the GEMM takes the rows (`ll_mxfp8.DISPATCH_ROWS` may cap it).
    mx = ll_mxfp8.MX_INPUTS[0] and residual.shape[0] <= min(
        ll_mxfp8.MX_INPUT_ROWS, ll_mxfp8.DISPATCH_ROWS[0]
    )
    normed, stream, codes, scales = instance(
        hidden_states, residual, norm_weight, quant=not mx, mx=mx,
        region=region, mx_swizzled=mx,
    )  # fmt: skip
    gemv.set_prequantized(normed, codes, scales, mx=mx)
    return normed, stream


def layer_input(
    hidden_states: torch.Tensor | MoEOutput | MoEPartials,
    residual: torch.Tensor,
    norm: RMSNorm,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The layer's input all-reduce + residual add + RMSNorm. A MoE output
    left unfinalized goes through the Lamport kernels, which also quantize the
    normalized rows for the attention's first linear."""
    if isinstance(hidden_states, torch.Tensor):
        instance = active()
        if (
            small_m_moe.LAMPORT_PLAIN[0]
            and instance is not None
            and instance.supports(hidden_states.shape[0])
            and norm.variance_epsilon == instance.eps
        ):
            # A finalized MoE output (the small-M engine's) on the Lamport kernels,
            # which also quantize the normalized rows for the next linear.
            return attention_input(instance, hidden_states, residual, norm.weight)
        return fused_allreduce_rms_norm(hidden_states, residual, norm)
    instance = active()
    assert instance is not None
    return attention_input(instance, hidden_states, residual, norm.weight)


def region_input(
    hidden_states: torch.Tensor | MoEOutput | MoEPartials,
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
    normed, stream = attention_input(
        instance,
        hidden_states,
        residual,
        norm.weight,
        region=Region(
            betas,
            cycle_input=cycle_input if beta is not None else None,
            gate_weight=gate.weight if gate is not None else None,
            gate_bias=gate.bias if gate is not None else None,
            cycle_output=cycle_output,
        ),
    )
    next_beta = betas[1, :tokens, None] if gate is not None else None
    return stream, normed, cycle_output, next_beta


def final_norm(
    hidden_states: torch.Tensor | MoEOutput | MoEPartials,
    residual: torch.Tensor,
    norm: RMSNorm,
) -> torch.Tensor:
    """The model's last all-reduce + residual add + RMSNorm."""
    if isinstance(hidden_states, torch.Tensor):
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
        and not instance.two_shot(tokens)
        and (_publish_rows[0] is None or tokens <= _publish_rows[0])
        and layer.post_attention_layernorm.variance_epsilon == instance.eps
    ):
        gemv.publish_next(
            layer.self_attn.o_proj, instance.mailbox(), instance.published
        )


def attention_output(
    layer: Any, hidden_states: torch.Tensor, residual: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The attention's all-reduce + residual add + RMSNorm. Into a MoE, the
    Lamport kernels also quantize the normalized rows as the MoE takes them:
    NVFP4 for the low-latency NVFP4 experts (`ll_moe_nvfp4`) and the one-kernel
    NVFP4 MoE (`_NvDeferred`), MXFP8 and DeepGEMM FP8 otherwise; nothing for the
    small-M engine (BF16 rows)."""
    norm = layer.post_attention_layernorm
    gemv.publish_next(None)
    instance = active()
    tokens = hidden_states.shape[0]
    if (
        instance is None
        or not isinstance(layer.mlp, DeepseekV2MoE)
        or not instance.supports(tokens)
        or norm.variance_epsilon != instance.eps
    ):
        return fused_allreduce_rms_norm(hidden_states, residual, norm)
    small_m = getattr(layer.mlp, "_glm_loop_small_m", None)
    plan = small_m.plan if small_m is not None else None
    if plan is not None and plan.covers(tokens):
        return instance(hidden_states, residual, norm.weight)
    ll = getattr(layer.mlp, "_glm_loop_ll_nvfp4", None)
    ll_plan = ll.plan if ll is not None else None
    if ll_plan is not None and ll_plan.covers(tokens):
        # The experts' NVFP4 input quantization, written by the norm itself.
        normed, residual, codes, scales = instance(
            hidden_states, residual, norm.weight, nvfp4=ll_plan.input_scale
        )
        _nvfp4_input[0] = (normed, codes, scales)
        return normed, residual
    nv = getattr(layer.mlp, "_glm_loop_mega_nv", None)
    nv_plan = nv.plan if nv is not None else None
    if nv_plan is not None and nv_plan.covers(tokens):
        normed, residual, codes, scales = instance(
            hidden_states, residual, norm.weight, nvfp4=nv_plan.a1_gscale
        )
        _quantized[0] = (normed, codes, scales, None, None)
        return normed, residual
    normed, residual, codes, scales, mx_codes, mx_scales = instance(
        hidden_states, residual, norm.weight, quant=True, mx=True
    )
    _quantized[0] = (normed, mx_codes, mx_scales, codes, scales)
    return normed, residual


def run_mlp(
    layer: Any, hidden_states: torch.Tensor
) -> torch.Tensor | MoEOutput | MoEPartials:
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
    tokens `MegaMx` runs them as one kernel with the same numerics; with the
    low-latency routed experts (`ll_moe_mxfp8`), its fused persistent GEMMs
    take the rows they cover, bitwise `MegaMx`'s or TRTLLM-Gen's rows."""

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
        self.ll = None
        bias = self.routed.e_score_correction_bias
        if (
            self.mega is not None
            and ll_moe_mxfp8.ENABLED[0]
            and ll_moe_mxfp8.LowLatencyMxfp8Moe.supported(bias)
        ):
            # The experts `MegaMx` takes (its checks: shapes, served layout).
            quant = fused.quant_config
            self.ll = ll_moe_mxfp8.LowLatencyMxfp8Moe(
                self.routed.w13_weight,
                quant.w1_scale,
                self.routed.w2_weight,
                quant.w2_scale,
                bias,
                self.routed.routed_scaling_factor,
            )
            logger.info_once(
                "GLM Loop low-latency MXFP8 MoE: fused persistent GEMMs at %d-%d rows",
                ll_moe_mxfp8.MIN_ROWS,
                ll_moe_mxfp8.DISPATCH_ROWS[0],
            )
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
        if self.ll is not None:
            self.ll.process_weights_after_loading()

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
            self.ll is not None
            and self.ll.covers(tokens)
            and logits.dtype == torch.float32
        ):
            if quantized is None:
                a1q, a1q_scale = mxfp8_e4m3_quantize(x, False, 0)
            rows, weights, permute = self.ll(
                a1q, a1q_scale.view(torch.uint8).view(tokens, -1), logits
            )
            main.wait_stream(side)
            shared.record_stream(main)
            if not defer:
                # TRTLLM-Gen's MXFP8 finalize + BF16 shared add, bitwise (as
                # `MegaMx`'s) at every row count the plan takes.
                return finalize_routes(rows, permute, weights, shared, stock_order=True)
            return MoEOutput(
                routed=UnfinalizedMoEOutput(
                    gemm2_permuted=rows,
                    expert_weights=weights,
                    expanded_idx_to_permuted_idx=permute,
                ),
                shared_output=shared,
            )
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


class _NvDeferred(_MxDeferred):
    """TRTLLM-Gen NVFP4 routed experts at TP4 as `MegaNv` runs them in one
    kernel (stock input quantization, routing and gated epilogue), stopping
    before the top-k finalize, with the shared expert beside them on a side
    stream, at up to `_NV_ROWS` rows; other steps take the layer's forward."""

    def __init__(self, moe: DeepseekV2MoE, impl: Any, fused: Any):
        # The experts' static input global scale (element 0, as
        # `scaled_fp4_quant` and the boundary's NVFP4 norm read it).
        self.a1_gscale = fused.quant_config.a1_gscale.float().flatten()[:1]
        super().__init__(moe, impl, fused)

    def covers(self, rows: int) -> bool:
        return self.mega is not None and 1 <= rows <= _NV_ROWS[0]

    def _build_mega(self) -> Any:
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
            and not fused.expects_unquantized_inputs
            and routed.global_num_experts == fused.local_num_experts
            and quant.w1_scale is not None
            and quant.w2_scale is not None
            and quant.g1_alphas is not None
            and quant.g2_alphas is not None
            and quant.a1_gscale is not None
            and not quant.is_scale_swizzled
            and mega_moe_nv.supported(
                routed.w13_weight,
                quant.w1_scale,
                routed.w2_weight,
                quant.w2_scale,
                fused.topk,
            )
        ):
            return None
        logger.info_once(
            "GLM Loop specialized decode: one-kernel NVFP4 MoE up to %d rows",
            _NV_ROWS[0],
        )
        return mega_moe_nv.MegaNv(
            routed.w13_weight,
            quant.w1_scale,
            routed.w2_weight,
            quant.w2_scale,
            routed.e_score_correction_bias,
            quant.g1_alphas,
            cast(Any, fused).g1_scale_c,
            quant.g2_alphas,
            scale=routed.routed_scaling_factor,
        )

    @staticmethod
    def build(moe: DeepseekV2MoE) -> "_NvDeferred | None":
        from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
            TrtLlmNvFp4ExpertsMonolithic,
        )

        routed = moe.experts.routed_experts
        impl = getattr(getattr(routed.quant_method, "moe_kernel", None), "impl", None)
        fused = getattr(impl, "fused_experts", None)
        if (
            moe.shared_experts is None
            or moe.is_sequence_parallel
            or moe.experts.gate is None
            or not isinstance(fused, TrtLlmNvFp4ExpertsMonolithic)
            or routed.expert_map is not None
            or routed.apply_router_weight_on_input
            or getattr(routed, "routing_sink", None) is not None
        ):
            return None
        plan = _NvDeferred(moe, impl, fused)
        return plan if plan.mega is not None else None

    def __call__(
        self,
        x: torch.Tensor,
        quantized: tuple[torch.Tensor | None, ...] | None = None,
        defer: bool = True,
    ) -> torch.Tensor | MoEOutput:
        """As `_MxDeferred`; `quantized` is `x`'s NVFP4 codes and E4M3 scales
        (`scaled_fp4_quant` with `a1_gscale`) and the shared expert's DeepGEMM
        FP8 codes and packed scales (or None), if a boundary made them."""
        from vllm import _custom_ops as ops

        moe, mega = self.moe, self.mega
        assert mega is not None
        a1q = a1q_scale = codes = scales = None
        if quantized is not None:
            a1q, a1q_scale, codes, scales = quantized
        main = torch.cuda.current_stream()
        side = _side_stream(x.device)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            shared = self._shared(x, codes, scales)
        tokens = x.shape[0]
        if self.early_gate and router_gate.supported(moe.gate, x):
            logits = router_gate.logits(moe.gate, x)
        else:
            logits, _ = moe.gate(x)
        if a1q is None or a1q_scale is None:
            a1q, a1q_scale = ops.scaled_fp4_quant(
                x, self.a1_gscale, is_sf_swizzled_layout=False
            )
        rows, weights, permute, _ = mega(
            a1q.view(torch.uint8)[:tokens],
            a1q_scale.view(torch.uint8)[:tokens],
            logits.float().contiguous(),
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


def install_moe(moe: DeepseekV2MoE) -> None:
    """Let `moe` leave its routes open for a fused boundary (`run_mlp`) and
    take its input as a boundary quantized it (`attention_output`); every
    other call takes its existing forward."""
    inner = moe.forward
    slot = gemv.add_plan(moe, lambda: _MxDeferred.build(moe))
    small_m = None
    sparse_mla.ENABLED[0] = sparse_mla.enabled(get_current_vllm_config())
    if small_m_moe.enabled(get_current_vllm_config()):
        small_m_moe.LAMPORT_PLAIN[0] = True
        small_m_moe.EARLY_GATE[0] = pdl_audit_enabled(get_current_vllm_config())

        def build_small_m():
            return small_m_moe.SmallMMoePlan.build(moe)

        small_m = gemv.add_plan(moe, build_small_m)
        # The attention's boundary into this MoE reads it (`attention_output`).
        cast(Any, moe)._glm_loop_small_m = small_m
    ll_nvfp4 = None
    # Read by the MXFP8 layers' plan (`_MxDeferred`).
    ll_moe_mxfp8.enabled(get_current_vllm_config())
    if ll_moe_nvfp4.enabled(get_current_vllm_config()):
        ll_nvfp4 = gemv.add_plan(
            moe, lambda: ll_moe_nvfp4.LowLatencyNvfp4Moe.build(moe)
        )
        # The attention's boundary into this MoE reads it (`attention_output`).
        cast(Any, moe)._glm_loop_ll_nvfp4 = ll_nvfp4
    mega_nv = None
    if decode_opt(get_current_vllm_config(), "glm_loop_mega_moe_nv"):
        _NV_ROWS[0] = max_rows(
            get_current_vllm_config(), "mega_moe_nv", mega_moe_nv.MegaNv.SERVE_TOKENS
        )
        mega_nv = gemv.add_plan(moe, lambda: _NvDeferred.build(moe))
        # The attention's boundary into this MoE reads it (`attention_output`).
        cast(Any, moe)._glm_loop_mega_nv = mega_nv
    if moe.shared_experts is not None:
        gemv.use(moe.shared_experts.gate_up_proj, "prequant")

    def forward(
        hidden_states: torch.Tensor, already_sequence_parallel: bool = False
    ) -> torch.Tensor | MoEOutput | MoEPartials:
        plan = slot.plan
        boundary = _deferring[0]
        nvfp4_input, _nvfp4_input[0] = _nvfp4_input[0], None
        if (
            small_m is not None
            and small_m.plan is not None
            and small_m.plan.covers(hidden_states.shape[0])
        ):
            _quantized[0] = None
            # Into a fused boundary, its publish runs the engine's finalize.
            finalize = boundary is None or not boundary.takes_partials(
                hidden_states.shape[0]
            )
            out = small_m.plan(hidden_states, finalize=finalize)
            return out
        if (
            ll_nvfp4 is not None
            and ll_nvfp4.plan is not None
            and ll_nvfp4.plan.covers(hidden_states.shape[0])
            and not already_sequence_parallel
        ):
            _quantized[0] = None
            quantized = (
                nvfp4_input[1:]
                if nvfp4_input is not None and nvfp4_input[0] is hidden_states
                else None
            )
            return ll_nvfp4.plan(hidden_states.contiguous(), boundary, quantized)
        quantized, _quantized[0] = _quantized[0], None
        if quantized is not None and quantized[0] is not hidden_states:
            quantized = None
        if (
            mega_nv is not None
            and mega_nv.plan is not None
            and mega_nv.plan.covers(hidden_states.shape[0])
            and not already_sequence_parallel
        ):
            plan = mega_nv.plan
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

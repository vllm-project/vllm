# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.moe_output import permuted_moe_output
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fused_moe.router.fused_moe_router import (
    FusedMoERouter,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quant_dequant,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
    kMxfp8Dynamic,
)
from vllm.triton_utils import triton

__all__ = [
    "AiterAsmW4A16Experts",
    "AiterW4A16Experts",
    "AiterW4A16ExpertsMonolithic",
    "aiter_triton_kernel_w4a16_moe_forward",
]


def _aiter_w4a16_silu_via_a8w4(
    hidden_states: torch.Tensor,
    w1_data,
    w2_data,
    w1_wscale,
    w2_wscale,
    w1_bias,
    w2_bias,
    routing_data,
    gather_idx,
    scatter_idx,
    gammas,
    apply_router_weight_on_input: bool,
    swiglu_limit: float,
    unpadded_N_w1,
    unpadded_K_w1,
    unpadded_N_w2,
    unpadded_K_w2,
) -> torch.Tensor:
    """MXFP4 w4a16 MoE with a SILU (concatenated `[gate | up]`) activation."""
    from aiter.ops.triton.fusions.fused_clamp_act_mul import fused_clamp_act_mul
    from aiter.ops.triton.quant import dynamic_mxfp8_quant

    try:
        from aiter.ops.triton.moe.moe_op_gemm_a8w4 import moe_gemm_a8w4
    except ImportError:
        from aiter.ops.triton.moe_op_gemm_a8w4 import moe_gemm_a8w4

    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        get_aiter_mx_scale_swizzle,
    )

    swz = get_aiter_mx_scale_swizzle()
    quant_dtype = torch.float8_e4m3fn

    g1_gammas = gammas if apply_router_weight_on_input else None
    g2_gammas = None if apply_router_weight_on_input else gammas

    hidden_q, a1_scale = dynamic_mxfp8_quant(hidden_states, quant_dtype=quant_dtype)
    raw_gate_up = moe_gemm_a8w4(
        hidden_q,
        w1_data,
        a1_scale,
        w1_wscale,
        None,
        None,
        w1_bias,
        routing_data,
        gather_indx=gather_idx,
        gammas=g1_gammas,
        swizzle_mx_scale=swz,
        out_dtype=torch.bfloat16,
        apply_swiglu=False,
        unpadded_N=unpadded_N_w1,
        unpadded_K=unpadded_K_w1,
    )
    if unpadded_N_w1 is not None:
        raw_gate_up = raw_gate_up[:, :unpadded_N_w1]

    # convert interleaved -> chunked for kernel
    gate, up = raw_gate_up[:, ::2], raw_gate_up[:, 1::2]
    raw_gate_up = torch.cat((gate, up), dim=1).contiguous()

    interim_fp8, a2_scale = fused_clamp_act_mul(
        raw_gate_up,
        swiglu_limit=swiglu_limit,
        activation="silu",
        dtype_quant=quant_dtype,
        scale_dtype_fmt="ue8m0",
        quant_block_size=32,
    )

    out = moe_gemm_a8w4(
        interim_fp8,
        w2_data,
        a2_scale,
        w2_wscale,
        None,
        None,
        w2_bias,
        routing_data,
        scatter_indx=scatter_idx,
        gammas=g2_gammas,
        swizzle_mx_scale=swz,
        unpadded_N=unpadded_N_w2,
        unpadded_K=unpadded_K_w2,
    )
    return out


# TODO: Duplicated in aiter_mxfp4_w4a4_moe.py. Extract the code shared by the
# aiter_mxfp4_w4a*_moe.py experts (routing, EP, weight/scale setup).
def _aiter_ep_local_routing(
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    expert_map: torch.Tensor,
    num_local_experts: int,
    *,
    score_mode: str | None,
    bias: torch.Tensor | None,
    routed_scaling_factor: float,
    num_expert_group: int | None,
    topk_group: int | None,
    input_ids: torch.Tensor | None,
    hash_indices_table: torch.Tensor | None,
):
    from aiter.ops.triton.moe.moe_routing.routing import (
        ExptData,
        RoutingData,
        _compute_expt_data_internal,
        ep_sort_routing,
    )
    from aiter.ops.triton.moe.moe_routing.topk import (
        grouped_topk,
        hash_routing,
    )
    from aiter.ops.triton.moe.moe_routing.topk import (
        topk as aiter_topk,
    )

    n_tokens, n_experts = gating_output.shape
    if hash_indices_table is not None:
        assert score_mode == "sqrtsoftplus" and input_ids is not None
        expt_scal, expt_indx, _ = hash_routing(
            gating_output,
            hash_indices_table,
            input_ids.to(hash_indices_table.dtype),
            n_expts_act=topk,
            HIST_BLOCK_M=32,
            score_mode=score_mode,
            renorm=renormalize,
            routed_scaling_factor=routed_scaling_factor,
        )
    elif score_mode is not None:
        kwargs = dict(
            apply_softmax=False,
            score_mode=score_mode,
            bias=bias.float() if bias is not None else None,
            renorm=renormalize,
            routed_scaling_factor=routed_scaling_factor,
            HIST_BLOCK_M=32,
        )
        if num_expert_group is not None and num_expert_group > 1:
            expt_scal, expt_indx, _ = grouped_topk(
                gating_output,
                topk,
                num_expert_group=num_expert_group,
                topk_group=topk_group,
                **kwargs,
            )
        else:
            expt_scal, expt_indx, _ = aiter_topk(gating_output, topk, **kwargs)
    else:
        logits = gating_output if renormalize else torch.softmax(gating_output, -1)
        expt_scal, expt_indx, _ = aiter_topk(
            logits, topk, apply_softmax=renormalize, HIST_BLOCK_M=32
        )

    n_gates = n_tokens * topk
    block_m = max(16, min(triton.next_power_of_2(max(1, n_gates // n_experts)), 128))
    expt_data_bufs = _compute_expt_data_internal(
        num_local_experts, n_gates, block_m, gating_output.device
    )
    hist, gather_idx, scatter_idx, gate_scal, gate_valid, _ = ep_sort_routing(
        expt_scal,
        expt_indx,
        expert_map,
        num_local_experts,
        None,
        n_tokens,
        topk,
        n_gates,
        expt_data_bufs,
    )
    hist = hist[:num_local_experts]
    expt_data = ExptData(hist, *expt_data_bufs[:3])
    routing_data = RoutingData(
        block_m,
        gate_scal,
        hist,
        num_local_experts,
        topk,
        expt_data,
        topk_ids=expt_indx,
    )
    return routing_data, gather_idx, scatter_idx, gate_valid


def aiter_triton_kernel_w4a16_moe_forward(
    hidden_states: torch.Tensor,
    w1,
    w2,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    activation: MoEActivation = MoEActivation.SWIGLUOAI,
    quant_config: FusedMoEQuantConfig | None = None,
    apply_router_weight_on_input: bool = False,
    global_num_experts: int = -1,
    expert_map: torch.Tensor | None = None,
    unpadded_N_w1=None,
    unpadded_K_w1=None,
    unpadded_N_w2=None,
    unpadded_K_w2=None,
    num_expert_group: int | None = None,
    topk_group: int | None = None,
    e_score_correction_bias: torch.Tensor | None = None,
    routed_scaling_factor: float | None = None,
    score_mode: str | None = None,
    input_ids: torch.Tensor | None = None,
    hash_indices_table: torch.Tensor | None = None,
    activation_config: ApplyMoEActivationConfig | None = None,
    routing_replay_out: torch.Tensor | None = None,
):
    assert quant_config is not None and rocm_aiter_ops.is_enabled()
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        get_aiter_mx_scale_swizzle,
    )
    from vllm.platforms.rocm import on_gfx950, on_gfx1250

    try:
        from aiter.ops.triton.moe.moe_op_gemm_a16w4 import moe_gemm_a16w4
    except ImportError:
        from aiter.ops.triton.moe_op_gemm_a16w4 import moe_gemm_a16w4
    try:
        from aiter.ops.triton.moe.moe_routing import routing as _routing_mod
    except ImportError:
        from aiter.ops.triton.moe_routing import routing as _routing_mod

    if on_gfx1250():
        _routing_mod.is_tdm_avail = lambda: False
    aiter_routing = _routing_mod.routing

    scale = routed_scaling_factor if routed_scaling_factor is not None else 1.0
    gate_valid = None
    if expert_map is not None:
        routing_data, gather_idx, scatter_idx, gate_valid = _aiter_ep_local_routing(
            gating_output,
            topk,
            renormalize,
            expert_map,
            w1.storage.data.shape[0],
            score_mode=score_mode,
            bias=e_score_correction_bias,
            routed_scaling_factor=scale,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            input_ids=input_ids,
            hash_indices_table=hash_indices_table,
        )
    elif hash_indices_table is not None:
        assert score_mode == "sqrtsoftplus" and input_ids is not None
        # Same block_m heuristic as aiter's routing().
        n_tokens, n_experts = gating_output.shape
        block_m = max(
            16, min(triton.next_power_of_2(max(1, n_tokens * topk // n_experts)), 128)
        )
        routing_data, gather_idx, scatter_idx = _routing_mod.routing_from_hash(
            gating_output,
            hash_indices_table,
            input_ids,
            topk,
            block_m,
            score_mode=score_mode,
            renorm=renormalize,
            routed_scaling_factor=scale,
        )
    elif score_mode is not None:
        use_grouped_topk = num_expert_group is not None and num_expert_group > 1
        routing_data, gather_idx, scatter_idx = aiter_routing(
            gating_output,
            topk,
            score_mode=score_mode,
            bias=(
                e_score_correction_bias.float()
                if e_score_correction_bias is not None
                else None
            ),
            renorm=renormalize,
            routed_scaling_factor=scale,
            use_grouped_topk=use_grouped_topk,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
        )
    else:
        routing_data, gather_idx, scatter_idx = aiter_routing(
            gating_output, topk, sm_first=not renormalize
        )

    if routing_replay_out is not None:
        topk_ids = routing_data.topk_ids
        assert topk_ids is not None, "aiter routing must expose topk_ids"
        routing_replay_out[: topk_ids.shape[0]].copy_(topk_ids)

    if on_gfx1250():
        # EP leaves gather slots past the live gates unwritten.
        gather_src = (gather_idx.to(torch.long) // topk).clamp_(
            0, hidden_states.shape[0] - 1
        )
        hidden_states = hidden_states[gather_src]
        gather_idx = None

    assert quant_config.w1_precision is not None
    assert quant_config.w2_precision is not None

    w1_data = w1.storage.data
    w2_data = w2.storage.data
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        weight_mx_scale,
    )

    w1_wscale = weight_mx_scale(quant_config.w1_precision).storage.data
    w2_wscale = weight_mx_scale(quant_config.w2_precision).storage.data

    gammas = routing_data.gate_scal if routing_data else None

    swiglu_alpha = (
        quant_config.gemm1_alpha if quant_config.gemm1_alpha is not None else 1.0
    )
    # 7.0 is the SwigluOAI clamp, so only default to it for that activation;
    # a plain-SILU model that configures no limit must not be clamped.
    if quant_config.gemm1_clamp_limit is not None:
        swiglu_limit = quant_config.gemm1_clamp_limit
    elif activation == MoEActivation.SWIGLUOAI:
        swiglu_limit = 7.0
    else:
        swiglu_limit = None

    # SILU on gfx1250: use the verified a8w4 kernel (dynamic MXFP8); a16w4 faults.
    if activation == MoEActivation.SILU and on_gfx1250():
        if expert_map is not None:
            raise NotImplementedError(
                "Expert parallelism is not supported for SILU on gfx1250 "
                "(the a8w4 fallback kernel has no expert_map support)."
            )
        return _aiter_w4a16_silu_via_a8w4(
            hidden_states,
            w1_data,
            w2_data,
            w1_wscale,
            w2_wscale,
            quant_config.w1_bias,
            quant_config.w2_bias,
            routing_data,
            gather_idx,
            scatter_idx,
            gammas,
            apply_router_weight_on_input,
            # fused_clamp_act_mul encodes "no clamp" as 0, not None.
            swiglu_limit if swiglu_limit is not None else 0.0,
            unpadded_N_w1,
            unpadded_K_w1,
            unpadded_N_w2,
            unpadded_K_w2,
        )

    # SILU: silu(gate) * up — same kernel, just no "+1" residual in swiglu.
    swiglu_add_residual = activation != MoEActivation.SILU
    if activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE:
        # The clamp, alpha and beta `apply_moe_activation` resolves for it.
        assert activation_config is not None
        assert activation_config.clamp_limit is not None, (
            "SWIGLUOAI_UNINTERLEAVE requires gemm1_clamp_limit"
        )
        assert activation_config.beta in (0.0, 1.0), (
            "aiter's fused swiglu multiplies by up or (up + 1); "
            f"beta={activation_config.beta} cannot be expressed"
        )
        swiglu_alpha = activation_config.alpha
        swiglu_limit = activation_config.clamp_limit
        swiglu_add_residual = activation_config.beta == 1.0

    swz = get_aiter_mx_scale_swizzle()

    # AITER's gfx950 Gluon a16w4 kernel (default backend="None"/auto-detect
    # picks it) calls a Triton-Gluon AMD API that isn't available in vLLM's
    # pinned Triton, so force the Triton backend on gfx950. gfx1250 already
    # used Gluon before this and is unaffected, so leave it on auto-detect.
    a16w4_backend = "triton" if on_gfx950() else None

    intermediate = moe_gemm_a16w4(
        hidden_states,
        w1_data,
        None,
        w1_wscale,
        None,
        None,
        quant_config.w1_bias,
        routing_data,
        gather_indx=gather_idx,
        gammas=gammas if apply_router_weight_on_input else None,
        swizzle_mx_scale=swz,
        apply_swiglu=True,
        alpha=swiglu_alpha,
        limit=swiglu_limit,
        swiglu_add_residual=swiglu_add_residual,
        unpadded_N=unpadded_N_w1,
        unpadded_K=unpadded_K_w1,
        backend=a16w4_backend,
        gate_valid=gate_valid,
    )

    out = moe_gemm_a16w4(
        intermediate,
        w2_data,
        None,
        w2_wscale,
        None,
        None,
        quant_config.w2_bias,
        routing_data,
        scatter_indx=scatter_idx,
        gammas=None if apply_router_weight_on_input else gammas,
        swizzle_mx_scale=swz,
        unpadded_N=unpadded_N_w2,
        unpadded_K=unpadded_K_w2,
        backend=a16w4_backend,
        gate_valid=gate_valid,
    )

    return out


class AiterW4A16ExpertsMonolithic(mk.FusedMoEExpertsMonolithic):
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
        from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
            prepare_triton_mxfp4_weights,
        )

        return prepare_triton_mxfp4_weights(
            layer,
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
            interleave_gate_up=True,
            scale_kwidth=8 if layer.moe_config.activation != MoEActivation.SILU else 4,
        )

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        super().__init__(moe_config, quant_config)
        self.topk = moe_config.experts_per_token
        self.renormalize = moe_config.routing_method in (
            RoutingMethodType.Renormalize,
            RoutingMethodType.RenormalizeNaive,
            RoutingMethodType.DeepseekV4,
            RoutingMethodType.DeepSeekV3,
            RoutingMethodType.MiniMax2,
        )

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_expert_bias() -> bool:
        return True

    @staticmethod
    def is_supported_config(
        cls, moe_config, weight_key, activation_key, activation_format
    ):
        supported, reason = super().is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )
        if not supported:
            return supported, reason

        from vllm.platforms.rocm import on_gfx1250

        parallel_config = moe_config.moe_parallel_config
        if moe_config.has_hash_routing and parallel_config.dp_size > 1:
            return False, (
                "kernel does not support hash routing with data parallelism: "
                "the naive DP prepare/finalize all-gathers router logits across "
                "DP ranks but not input_ids, so hash routing would index "
                "out of range"
            )
        if (
            parallel_config.use_ep
            and moe_config.activation == MoEActivation.SILU
            and on_gfx1250()
        ):
            return False, (
                "kernel does not support expert parallelism with SILU on "
                "gfx1250: SILU falls back to the a8w4 kernel there, which "
                "takes no expert_map"
            )
        return True, None

    @staticmethod
    def _supports_current_device() -> bool:
        if not rocm_aiter_ops.is_enabled():
            return False
        from vllm.platforms.rocm import on_gfx942, on_gfx950, on_gfx1250

        return on_gfx942() or on_gfx950() or on_gfx1250()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) == (kMxfp4Static, None)

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in (
            MoEActivation.SWIGLUOAI,
            MoEActivation.SWIGLUOAI_UNINTERLEAVE,
            MoEActivation.SILU,
        )

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        # DP+EP unsupported unless using the naive all-gather/reduce-scatter all2all
        return (
            not moe_parallel_config.use_all2all_kernels
            or moe_parallel_config.use_ag_rs_all2all_kernels
        ) and not moe_parallel_config.enable_eplb

    @staticmethod
    def _supports_routing_method(
        routing_method: RoutingMethodType,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return routing_method in [
            RoutingMethodType.Renormalize,
            RoutingMethodType.RenormalizeNaive,
            RoutingMethodType.DeepseekV4,
            RoutingMethodType.DeepSeekV3,
            RoutingMethodType.MiniMax2,
        ]

    @staticmethod
    def _supports_hash_routing() -> bool:
        return True

    @staticmethod
    def _supports_router_logits_dtype(
        router_logits_dtype: torch.dtype | None,
        routing_method: RoutingMethodType,
    ) -> bool:
        return True

    def supports_routing_replay_capture(self) -> bool:
        return True

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    def apply(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        router_logits: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        num_expert_group: int | None = None,
        e_score_correction_bias: torch.Tensor | None = None,
        routed_scaling_factor: float | None = None,
        topk_group: int | None = None,
        routing_replay_out: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        hash_indices_table: torch.Tensor | None = None,
    ) -> torch.Tensor:
        routing_method = self.moe_config.routing_method
        if routing_method == RoutingMethodType.DeepseekV4:
            score_mode = "sqrtsoftplus"
        elif routing_method in (
            RoutingMethodType.DeepSeekV3,
            RoutingMethodType.MiniMax2,
        ):
            # MiMo-V2.6, MiniMax: an ungrouped sigmoid router with a per-expert
            # correction bias. aiter's flat top-k implements this natively
            # (select on sigmoid(logits) + bias, return the unbiased sigmoid
            # scores).
            assert e_score_correction_bias is not None, (
                f"{routing_method.name} routing requires e_score_correction_bias"
            )
            score_mode = "sigmoid"
        else:
            score_mode = None
        return aiter_triton_kernel_w4a16_moe_forward(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            gating_output=router_logits,
            topk=self.topk,
            renormalize=self.renormalize,
            activation=activation,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            quant_config=self.quant_config,
            apply_router_weight_on_input=apply_router_weight_on_input,
            unpadded_N_w1=None,
            unpadded_K_w1=None,
            unpadded_N_w2=None,
            unpadded_K_w2=None,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            e_score_correction_bias=e_score_correction_bias,
            routed_scaling_factor=routed_scaling_factor,
            score_mode=score_mode,
            input_ids=input_ids,
            hash_indices_table=hash_indices_table,
            activation_config=self.activation_config,
            routing_replay_out=routing_replay_out,
        )


class AiterW4A16Experts(mk.FusedMoEExpertsModular):
    """MXFP4 W4A16 experts on aiter's Triton `moe_gemm_a16w4`, on the
    checkpoint's MXFP4 layout, with the activation run between the two GEMMs.

    Takes vLLM's top-k routing, so any router and non-gated activations work,
    and can stop after GEMM2 for a `post_gemm2_hook`.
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
        # `apply` reads the checkpoint layout as transposed views.
        return (
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        super().__init__(moe_config, quant_config)
        # Round both GEMM inputs to MXFP8 values when the experts were trained
        # against MXFP8 activations.
        self.emulate_mxfp8_activations = moe_config.qat_activation_key == kMxfp8Dynamic
        self._identity_expert_map: torch.Tensor | None = None

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        if not rocm_aiter_ops.is_fused_moe_enabled():
            return False
        from vllm.platforms.rocm import on_gfx942

        return on_gfx942()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) == (kMxfp4Static, None)

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        # Gated MXFP4 models keep their current backend until validated here.
        return activation == MoEActivation.RELU2_NO_MUL

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        # As the monolithic class: not validated with EPLB or other all2all.
        return (
            not moe_parallel_config.use_all2all_kernels
            or moe_parallel_config.use_ag_rs_all2all_kernels
        ) and not moe_parallel_config.enable_eplb

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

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
        # aiter allocates the GEMM outputs.
        return (0, 0), (M * topk, self.adjust_N_for_activation(N, activation)), (M, K)

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def _local_expert_map(
        self, expert_map: torch.Tensor | None, num_experts: int, device: torch.device
    ) -> torch.Tensor:
        if expert_map is not None:
            return expert_map
        if self._identity_expert_map is None:
            self._identity_expert_map = torch.arange(
                num_experts, dtype=torch.int32, device=device
            )
        return self._identity_expert_map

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
        if apply_router_weight_on_input:
            raise NotImplementedError(
                "AiterW4A16Experts does not apply router weights on the input."
            )
        from aiter.ops.triton.moe.moe_op_gemm_a16w4 import moe_gemm_a16w4

        from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a4_moe import (
            _aiter_ep_sort,
        )

        num_tokens, top_k = topk_ids.shape
        num_gates = num_tokens * top_k
        routing_data, gather_indx, scatter_indx, gate_valid = _aiter_ep_sort(
            topk_weights,
            topk_ids,
            self._local_expert_map(
                expert_map, global_num_experts, hidden_states.device
            ),
            w1.shape[0],
            global_num_experts,
            None,
        )
        assert self.w1_scale is not None and self.w2_scale is not None
        if self.emulate_mxfp8_activations:
            hidden_states = mxfp8_e4m3_quant_dequant(hidden_states)
        # [num_gates, N] rows in expert-sorted order; remote routes unwritten.
        gemm1 = moe_gemm_a16w4(
            hidden_states,
            w1.transpose(1, 2),
            None,
            self.w1_scale.transpose(1, 2),
            routing_data=routing_data,
            gather_indx=gather_indx,
            backend="triton",
        )
        act = _resize_cache(
            workspace2,
            (num_gates, self.adjust_N_for_activation(w1.shape[1], activation)),
        )
        self.activation(activation, act, gemm1)
        if self.emulate_mxfp8_activations:
            mxfp8_e4m3_quant_dequant(act, out=act)
        if not self._uses_post_gemm2_hook(num_tokens):
            # `ep_sort_routing` routes padding (`topk_ids == -1`) to expert 0.
            local_route = gate_valid.bool() & (topk_ids.reshape(-1) >= 0)
            # GEMM2 does the weighted top-k sum over the local routes.
            output.copy_(
                moe_gemm_a16w4(
                    act,
                    w2.transpose(1, 2),
                    None,
                    self.w2_scale.transpose(1, 2),
                    routing_data=routing_data,
                    scatter_indx=scatter_indx,
                    gammas=routing_data.gate_scal,
                    gate_valid=local_route.to(gate_valid.dtype),
                    backend="triton",
                )
            )
            return
        # [num_gates, K] unweighted rows in expert-sorted order.
        gemm2 = moe_gemm_a16w4(
            act,
            w2.transpose(1, 2),
            None,
            self.w2_scale.transpose(1, 2),
            routing_data=routing_data,
            backend="triton",
        )
        self._run_post_gemm2_hook(
            permuted_moe_output(
                gemm2, topk_weights, topk_ids, expert_map, scatter_indx
            ),
            output,
        )


class AiterAsmW4A16Experts(AiterW4A16Experts):
    """SiLU MXFP4 experts on aiter's `moe_w4a16`, or on the base class if it cannot."""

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
        from aiter.ops.asm.moe_w4a16 import moe_w4a16_prepare

        layer.moe_w4a16_ready = moe_w4a16_prepare(
            w13_weight, w2_weight, w13_weight_scale, w2_weight_scale
        )
        # The new layout has the checkpoint's names and shapes. Mark it in the
        # state dict, so that loading a saved one fails instead of converting twice.
        mark = w13_weight.new_ones(1) if layer.moe_w4a16_ready else None
        layer.register_buffer("moe_w4a16_layout", mark)
        return (
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self.moe_w4a16_ready = layer.moe_w4a16_ready

    @property
    def shared_experts_stream_tokens(self) -> int:
        config = self.moe_config
        flash = config.intermediate_size_per_partition == 2304
        unsharded = config.num_local_experts == config.num_experts
        return 4096 if flash and unsharded and self.moe_w4a16_ready else 0

    def apply_from_logits(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        router_logits: torch.Tensor,
        router: FusedMoERouter,
    ) -> torch.Tensor | None:
        if not self.moe_w4a16_ready:
            return None
        try:
            from aiter.ops.asm.moe_w4a16 import (
                moe_w4a16_from_logits,
                moe_w4a16_takes_logits,
            )
        except ImportError:
            return None
        rows, hidden = hidden_states.shape
        config = self.moe_config
        if not moe_w4a16_takes_logits(
            hidden, config.intermediate_size_per_partition, rows
        ):
            return None
        bias = router.plain_topk_bias()
        if (
            bias is None
            or router_logits.dtype != torch.float32
            or get_moe_padding_mask(rows) is not None
        ):
            return None
        return moe_w4a16_from_logits(
            hidden_states.contiguous(),
            w1,
            self.w1_scale,
            w2,
            self.w2_scale,
            router_logits.contiguous(),
            bias.data.float(),
            router.routed_scaling_factor,
        )

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def is_supported_config(
        cls, moe_config, weight_key, activation_key, activation_format
    ):
        supported, reason = super().is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )
        if not supported:
            return supported, reason
        try:
            from aiter.ops.asm.moe_w4a16 import moe_w4a16_supports
        except ImportError:
            return False, "installed aiter has no moe_w4a16 kernels"
        if not moe_w4a16_supports(
            moe_config.hidden_dim,
            moe_config.intermediate_size_per_partition,
            moe_config.experts_per_token,
            moe_config.num_experts,
            moe_config.swiglu_limit,
        ):
            return False, "kernel does not support this expert shape"
        return True, None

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
        if not self.moe_w4a16_ready:
            return super().apply(
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                a2_scale,
                workspace13,
                workspace2,
                expert_tokens_meta,
                apply_router_weight_on_input,
            )
        from aiter.ops.asm.moe_w4a16 import moe_w4a16

        moe_w4a16(
            hidden_states,
            w1,
            self.w1_scale,
            w2,
            self.w2_scale,
            topk_weights,
            topk_ids,
            expert_map,
            output,
            use_index_add=True,
        )

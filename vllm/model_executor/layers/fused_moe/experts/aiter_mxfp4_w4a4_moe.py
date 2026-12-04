# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Dynamic,
    kMxfp4Static,
)

__all__ = [
    "AiterW4A4Experts",
    "AiterW4A4ExpertsMonolithic",
    "aiter_triton_kernel_w4a4_moe_forward",
]


def _aiter_raw(t):
    if t is None or isinstance(t, torch.Tensor):
        return t
    return t.storage.data if hasattr(t, "storage") else t


def aiter_triton_kernel_w4a4_moe_forward(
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
    preshuffle_weights: bool = False,
):
    assert quant_config is not None and rocm_aiter_ops.is_enabled()

    from aiter.ops.triton.moe.moe_op_gemm_a4w4 import moe_gemm_a4w4, mxfp4_quant

    try:
        from aiter.ops.triton.moe.moe_routing import routing as _routing_mod
    except ImportError:
        from aiter.ops.triton.moe_routing import routing as _routing_mod

    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        get_aiter_mx_scale_swizzle,
    )
    from vllm.platforms.rocm import on_gfx1250

    aiter_routing = _routing_mod.routing

    gating_output = torch.nan_to_num(gating_output, nan=0.0, posinf=0.0, neginf=0.0)

    if hash_indices_table is not None:
        assert input_ids is not None, "hash routing requires input_ids"
        n_tokens, n_expts_tot = gating_output.shape
        tokens_per_expt = max(1, n_tokens * topk // n_expts_tot)
        block_m = max(16, min(1 << (tokens_per_expt - 1).bit_length(), 128))
        routing_data, gather_idx, scatter_idx = _routing_mod.routing_from_hash(
            gating_output,
            hash_indices_table,
            input_ids.to(hash_indices_table.dtype),
            topk,
            block_m,
            score_mode=score_mode or "sqrtsoftplus",
            renorm=renormalize,
            routed_scaling_factor=(
                routed_scaling_factor if routed_scaling_factor is not None else 1.0
            ),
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
            routed_scaling_factor=(
                routed_scaling_factor if routed_scaling_factor is not None else 1.0
            ),
            use_grouped_topk=use_grouped_topk,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
        )
    else:
        routing_data, gather_idx, scatter_idx = aiter_routing(
            gating_output, topk, sm_first=not renormalize
        )

    w1_data = _aiter_raw(w1)
    w2_data = _aiter_raw(w2)
    w1_scale = _aiter_raw(quant_config.w1_scale)
    w2_scale = _aiter_raw(quant_config.w2_scale)

    gammas = routing_data.gate_scal if routing_data else None

    swiglu_limit = quant_config.gemm1_clamp_limit
    if swiglu_limit is None and activation != MoEActivation.SILU:
        swiglu_limit = 7.0
    # Every supported activation runs the swiglu fused into the GEMM1
    # epilogue, which reads gate/up interleaved along N (see the oracle's
    # weight prep). SILU is the same epilogue with alpha 1 and no residual:
    # plain silu(gate) * up, whatever gemm1_alpha / gemm1_beta say.
    assert AiterW4A4ExpertsMonolithic._supports_activation(activation), activation
    is_silu = activation == MoEActivation.SILU
    assert is_silu or quant_config.gemm1_beta in (None, 1.0), (
        "aiter's fused swiglu hardcodes the residual to (up + 1); "
        f"gemm1_beta={quant_config.gemm1_beta} cannot be expressed"
    )
    swiglu_kwargs: dict[str, object] = {
        "alpha": (
            1.0
            if is_silu or quant_config.gemm1_alpha is None
            else quant_config.gemm1_alpha
        ),
        "limit": swiglu_limit,
        "swiglu_add_residual": not is_silu and quant_config.gemm1_beta == 1.0,
    }
    swizzle_mx_scale = get_aiter_mx_scale_swizzle()

    x_q, x_scale = mxfp4_quant(hidden_states.to(torch.bfloat16))

    # The preshuffled weight is viewed as (E, K*16, N//16), so its last dim is
    # N//16 rather than N; aiter's launcher corrects the same way
    # (`if preshuffle_weights: N = N * 16`).
    n_w1 = w1_data.shape[-1] * 16 if preshuffle_weights else w1_data.shape[-1]
    # Quantize GEMM1's output to MXFP4 in its epilogue, feeding GEMM2 directly.
    fused_out_quant = (
        on_gfx1250()
        and (unpadded_N_w1 is None or unpadded_N_w1 == n_w1)
        and (n_w1 // 2) % 32 == 0
    )

    # GEMM1: gate+up projection.
    raw_intermediate = moe_gemm_a4w4(
        x_q,
        w1_data,
        x_scale,
        w1_scale,
        bias=quant_config.w1_bias,
        routing_data=routing_data,
        gather_indx=gather_idx,
        gammas=gammas if apply_router_weight_on_input else None,
        preshuffle_weights=preshuffle_weights,
        swizzle_mx_scale=swizzle_mx_scale,
        apply_swiglu=True,
        out_mx_quant=fused_out_quant,
        **swiglu_kwargs,
    )

    if fused_out_quant:
        mid_q, mid_scale = raw_intermediate
    else:
        # The swiglu epilogue already halved N.
        intermediate = (
            raw_intermediate
            if unpadded_N_w1 is None
            else raw_intermediate[:, : unpadded_N_w1 // 2]
        )
        mid_q, mid_scale = mxfp4_quant(intermediate.to(torch.bfloat16))

    # GEMM2: down projection with scatter-reduce
    out = moe_gemm_a4w4(
        mid_q,
        w2_data,
        mid_scale,
        w2_scale,
        bias=quant_config.w2_bias,
        routing_data=routing_data,
        scatter_indx=scatter_idx,
        gammas=None if apply_router_weight_on_input else gammas,
        preshuffle_weights=preshuffle_weights,
        swizzle_mx_scale=swizzle_mx_scale,
        apply_swiglu=False,
    )

    return out


class AiterW4A4ExpertsMonolithic(mk.FusedMoEExpertsMonolithic):
    """Monolithic MXFP4 W4A4 expert using AITER Triton/Gluon kernels (gfx1250).

    Uses moe_gemm_a4w4 (auto-selects gluon backend on gfx1250) with dynamic
    MXFP4 activation quantization via mxfp4_quant.
    """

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
        # Weights are always preshuffled into the WMMA 16x16 tile order on
        # gfx1250 (the only arch this class runs on): the oracle interleaves
        # gate/up for every supported activation, which is the layout the tile
        # shuffle below assumes. Besides ~5.6% on the DeepSeek-V4-Pro MoE GEMMs
        # in isolation, the non-preshuffled gluon kernel returns intermittent
        # garbage on identical inputs at some tile configs; the preshuffled
        # one does not.
        self.preshuffle_weights = True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Shuffle the oracle's weights into the WMMA 16x16 tile order.

        The oracle leaves w13 gate/up-interleaved and both weights as
        [E, K/2, N] views of [E, N, K/2] storage, with the scales already
        swizzled for gfx1250; the preshuffled layout only reorders the weight
        bytes, so the scales are untouched.
        """
        if not self.preshuffle_weights:
            return
        # Expert biases are per output column, so the byte shuffle leaves them
        # as they are.

        from aiter.ops.shuffle import shuffle_weight
        from aiter.ops.triton.utils.shuffle import moe_weight_decode_view

        from vllm.model_executor.utils import replace_parameter

        for name in ("w13_weight", "w2_weight"):
            w = getattr(layer, name).data.transpose(1, 2).contiguous()  # [E, N, K/2]
            replace_parameter(
                layer, name, moe_weight_decode_view(shuffle_weight(w, layout=(16, 16)))
            )

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        supported, reason = mk.FusedMoEExperts.is_supported_config(
            cls,
            moe_config,
            weight_key,
            activation_key,
            activation_format,
        )
        if not supported:
            return supported, reason
        if moe_config.num_local_experts > moe_config.num_experts:
            return (
                False,
                "AiterW4A4ExpertsMonolithic does not support fused shared experts.",
            )
        return True, None

    @staticmethod
    def _supports_hash_routing() -> bool:
        return True

    @staticmethod
    def _supports_current_device() -> bool:
        if not rocm_aiter_ops.is_enabled():
            return False
        from vllm.platforms.rocm import on_gfx1250

        return on_gfx1250()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) == (kMxfp4Static, kMxfp4Dynamic)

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
        return (
            not moe_parallel_config.use_all2all_kernels
            and not moe_parallel_config.enable_eplb
            and moe_parallel_config.dp_size <= 1
        )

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
    def _supports_router_logits_dtype(
        router_logits_dtype: torch.dtype | None,
        routing_method: RoutingMethodType,
    ) -> bool:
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
        assert self.moe_config.intermediate_size_per_partition_unpadded is not None
        assert self.moe_config.hidden_dim_unpadded is not None
        routing_method = self.moe_config.routing_method
        if routing_method == RoutingMethodType.DeepseekV4:
            score_mode = "sqrtsoftplus"
        elif routing_method in (
            RoutingMethodType.DeepSeekV3,
            RoutingMethodType.MiniMax2,
        ):
            # Sigmoid scores + routing bias; grouped for DeepSeek-R1/V3,
            # ungrouped for MiniMax-M3.
            score_mode = "sigmoid"
        else:
            score_mode = None
        return aiter_triton_kernel_w4a4_moe_forward(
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
            unpadded_N_w1=(
                self.moe_config.intermediate_size_per_partition_unpadded * 2
            ),
            unpadded_K_w1=self.moe_config.hidden_dim_unpadded,
            unpadded_N_w2=self.moe_config.hidden_dim_unpadded,
            unpadded_K_w2=(self.moe_config.intermediate_size_per_partition_unpadded),
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            e_score_correction_bias=e_score_correction_bias,
            routed_scaling_factor=routed_scaling_factor,
            score_mode=score_mode,
            input_ids=input_ids,
            hash_indices_table=hash_indices_table,
            preshuffle_weights=self.preshuffle_weights,
        )


class AiterW4A4Experts(mk.FusedMoEExpertsModular):
    """Modular counterpart of `AiterW4A4ExpertsMonolithic`.

    Runs the same GEMMs on vLLM's top-k instead of the router logits, so it
    also runs the fused shared experts that the router appends to the top-k.
    """

    kept_constants: tuple[str, ...] = ("identity_expert_map",)

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        super().__init__(moe_config, quant_config)
        self.topk = moe_config.experts_per_token
        self.identity_expert_map = torch.arange(
            moe_config.num_local_experts,
            dtype=torch.int32,
            device=torch.accelerator.current_device_index(),
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Shuffle the oracle's weights into the WMMA 16x16 tile order.

        The oracle leaves w13 gate/up-interleaved and both weights as
        [E, K/2, N] views of [E, N, K/2] storage, with the scales already
        swizzled for gfx1250; the preshuffled layout only reorders the weight
        bytes, so the scales are untouched.
        """
        # Expert biases are per output column, so the byte shuffle leaves them
        # as they are.

        from aiter.ops.shuffle import shuffle_weight
        from aiter.ops.triton.utils.shuffle import moe_weight_decode_view

        from vllm.model_executor.utils import replace_parameter

        for name in ("w13_weight", "w2_weight"):
            w = getattr(layer, name).data.transpose(1, 2).contiguous()  # [E, N, K/2]
            replace_parameter(
                layer, name, moe_weight_decode_view(shuffle_weight(w, layout=(16, 16)))
            )

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return AiterW4A4ExpertsMonolithic._supports_current_device()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return AiterW4A4ExpertsMonolithic._supports_quant_scheme(
            weight_key, activation_key
        )

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return AiterW4A4ExpertsMonolithic._supports_activation(activation)

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        return (
            AiterW4A4ExpertsMonolithic._supports_parallel_config(moe_parallel_config)
            and not moe_parallel_config.use_ep
        )

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def workspace_dtype(self, act_dtype: torch.dtype) -> torch.dtype:
        return torch.bfloat16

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
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        from aiter.ops.triton.moe.moe_op_gemm_a4w4 import moe_gemm_a4w4, mxfp4_quant
        from aiter.ops.triton.moe.moe_routing.routing import (
            ExptData,
            RoutingData,
            _compute_expt_data_internal,
            ep_sort_routing,
        )

        from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
            get_aiter_mx_scale_swizzle,
        )
        from vllm.platforms.rocm import on_gfx1250

        assert expert_map is None and not apply_router_weight_on_input
        assert self.moe_config.intermediate_size_per_partition_unpadded is not None
        n_tokens, topk = topk_ids.shape
        n_gates = n_tokens * topk
        n_expts = self.identity_expert_map.numel()
        # The block_m that AITER's routing() picks for the routed top-k.
        tokens_per_expt = max(1, n_tokens * self.topk // global_num_experts)
        block_m = max(16, min(1 << (tokens_per_expt - 1).bit_length(), 128))
        expt_data_bufs = _compute_expt_data_internal(
            n_expts, n_gates, block_m, topk_ids.device
        )
        hist, gather_idx, scatter_idx, gate_scal, _, _ = ep_sort_routing(
            topk_weights,
            topk_ids,
            self.identity_expert_map,
            n_expts,
            None,
            n_tokens,
            topk,
            n_gates,
            expt_data_bufs,
        )
        # ep_sort_routing pads hist past the local experts.
        hist = hist[:n_expts]
        routing_data = RoutingData(
            block_m,
            gate_scal,
            hist,
            n_expts,
            topk,
            ExptData(hist, *expt_data_bufs[:3]),
        )

        quant_config = self.quant_config
        w1_data = _aiter_raw(w1)
        w2_data = _aiter_raw(w2)
        w1_scale = _aiter_raw(quant_config.w1_scale)
        w2_scale = _aiter_raw(quant_config.w2_scale)

        swiglu_limit = quant_config.gemm1_clamp_limit
        if swiglu_limit is None and activation != MoEActivation.SILU:
            swiglu_limit = 7.0
        # Every supported activation runs the swiglu fused into the GEMM1
        # epilogue, which reads gate/up interleaved along N (see the oracle's
        # weight prep). SILU is the same epilogue with alpha 1 and no residual:
        # plain silu(gate) * up, whatever gemm1_alpha / gemm1_beta say.
        assert self._supports_activation(activation), activation
        is_silu = activation == MoEActivation.SILU
        assert is_silu or quant_config.gemm1_beta in (None, 1.0), (
            "aiter's fused swiglu hardcodes the residual to (up + 1); "
            f"gemm1_beta={quant_config.gemm1_beta} cannot be expressed"
        )
        swiglu_kwargs: dict[str, object] = {
            "alpha": (
                1.0
                if is_silu or quant_config.gemm1_alpha is None
                else quant_config.gemm1_alpha
            ),
            "limit": swiglu_limit,
            "swiglu_add_residual": not is_silu and quant_config.gemm1_beta == 1.0,
        }
        swizzle_mx_scale = get_aiter_mx_scale_swizzle()

        x_q, x_scale = mxfp4_quant(hidden_states.to(torch.bfloat16))

        # The preshuffled weight is viewed as (E, K*16, N//16), so its last dim
        # is N//16 rather than N; aiter's launcher corrects the same way
        # (`if preshuffle_weights: N = N * 16`).
        n_w1 = w1_data.shape[-1] * 16
        unpadded_N_w1 = self.moe_config.intermediate_size_per_partition_unpadded * 2
        # Quantize GEMM1's output to MXFP4 in its epilogue, feeding GEMM2 directly.
        fused_out_quant = (
            on_gfx1250() and unpadded_N_w1 == n_w1 and (n_w1 // 2) % 32 == 0
        )

        # GEMM1: gate+up projection.
        raw_intermediate = moe_gemm_a4w4(
            x_q,
            w1_data,
            x_scale,
            w1_scale,
            bias=quant_config.w1_bias,
            routing_data=routing_data,
            gather_indx=gather_idx,
            gammas=None,
            preshuffle_weights=True,
            swizzle_mx_scale=swizzle_mx_scale,
            apply_swiglu=True,
            out_mx_quant=fused_out_quant,
            **swiglu_kwargs,
        )

        if fused_out_quant:
            mid_q, mid_scale = raw_intermediate
        else:
            # The swiglu epilogue already halved N.
            intermediate = raw_intermediate[:, : unpadded_N_w1 // 2]
            mid_q, mid_scale = mxfp4_quant(intermediate.to(torch.bfloat16))

        # GEMM2: down projection with scatter-reduce, written into `output`.
        moe_gemm_a4w4(
            mid_q,
            w2_data,
            mid_scale,
            w2_scale,
            bias=quant_config.w2_bias,
            routing_data=routing_data,
            scatter_indx=scatter_idx,
            gammas=gate_scal,
            preshuffle_weights=True,
            swizzle_mx_scale=swizzle_mx_scale,
            apply_swiglu=False,
            y_out=output,
        )

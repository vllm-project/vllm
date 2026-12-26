# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.trtllm_moe_base import (
    TrtLlmExpertsBase,
)
from vllm.model_executor.layers.fused_moe.moe_output import (
    UnfinalizedMoEOutput,
    convert_flashinfer_moe_output,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import (
    fi_moe_largest_bucket,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    activation_to_flashinfer_int,
    has_flashinfer_swiglustep_activation,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
)


def view_as_block_major_k(weight: torch.Tensor) -> torch.Tensor:
    """View packed storage, including legacy 4D IPC cache entries."""
    if weight.ndim == 4:
        return weight
    experts, rows, cols = weight.shape
    block_k = 128 // weight.element_size()
    return weight.view(experts, cols // block_k, rows, block_k)


class TrtLlmBf16ExpertsBase(TrtLlmExpertsBase):
    """BF16 unquantized TRTLLM-Gen MoE kernels. Shared base for modular and
    monolithic interfaces.
    """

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
        num_experts = (
            moe_config.num_logical_experts
            if cls.is_monolithic()
            else moe_config.num_experts
        )
        if not supported or num_experts <= 2048:
            return supported, reason
        return False, (
            "FlashInfer TRTLLM routing supports at most 2048 experts, "
            f"but got {num_experts}"
        )

    @staticmethod
    def supports_routing_replay_capture() -> bool:
        return True

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        super().__init__(moe_config, quant_config)
        self.gemm1_activation_params: dict[str, torch.Tensor] = {}
        if moe_config.activation == MoEActivation.SWIGLUSTEP:
            if any(
                value is not None
                for value in (
                    quant_config.gemm1_alpha,
                    quant_config.gemm1_beta,
                    moe_config.swiglu_alpha,
                    moe_config.swiglu_beta,
                )
            ):
                raise ValueError("SWIGLUSTEP does not support swiglu alpha/beta")
            limit = quant_config.gemm1_clamp_limit
            if limit is None:
                limit = moe_config.swiglu_limit
            self.gemm1_activation_params["gemm1_clamp_limit"] = torch.full(
                (self.local_num_experts,),
                7.0 if limit is None else float(limit),
                dtype=torch.float32,
                device=moe_config.device,
            )

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        """BF16 kernels support non-gated MoE via RELU2_NO_MUL."""
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        """Supports only unquantized inputs."""
        return weight_key is None and activation_key is None

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        if activation == MoEActivation.SWIGLUSTEP:
            return has_flashinfer_swiglustep_activation()
        return activation in [MoEActivation.SILU, MoEActivation.RELU2_NO_MUL]

    @staticmethod
    def _supports_router_logits_dtype(
        router_logits_dtype: torch.dtype | None,
        routing_method: RoutingMethodType,
    ) -> bool:
        return True

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True


class TrtLlmBf16ExpertsModular(TrtLlmBf16ExpertsBase, mk.FusedMoEExpertsModular):
    """BF16 unquantized TRTLLM-Gen MoE kernels. Supports modular interface.

    The TRTLLM-Gen kernel skips padding rows at tile granularity, so it can
    consume the padded contiguous layout produced by DeepEP v2.
    """

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.PaddedStandard

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        return (
            moe_parallel_config.use_all2all_kernels
            and not moe_parallel_config.use_ag_rs_all2all_kernels
            and not moe_parallel_config.use_deepep_ht_kernels
            and not moe_parallel_config.enable_eplb
        )

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        """Override to handle 4D BlockMajorK weights (E, K/bk, Mn, bk)."""
        if w1.dim() == 4:
            E = w1.shape[0]
            N = w1.shape[2]
            K = a1.size(-1)
            M = a1.size(0) if a1.dim() == 2 else a1.size(1)
            topk = topk_ids.size(1)
            return E, M, N, K, topk
        return super().moe_problem_size(a1, w1, w2, topk_ids)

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
        # The workspaces for this implementation are managed by FlashInfer.
        workspace1 = (0,)
        workspace2 = (0,)
        output = (M, K)

        return workspace1, workspace2, output

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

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
        import flashinfer
        from flashinfer.fused_moe import WeightLayout

        topk_ids = topk_ids.to(dtype=torch.int32)
        defer = self._uses_post_gemm2_hook(topk_ids.shape[0])

        workspace = self._get_workspace(
            hidden_states,
            quant_mode="bf16",
            hidden_size=self.hidden_dim,
            do_finalize=not defer,
            intermediate_size=self.intermediate_size_per_partition,
            num_experts=global_num_experts,
            top_k=topk_ids.size(1),
            activation_type=activation_to_flashinfer_int(activation),
            use_shuffled_weight=True,
            weight_layout=int(WeightLayout.BlockMajorK),
        )

        result = flashinfer.fused_moe.trtllm_bf16_routed_moe(
            topk_ids=(topk_ids, topk_weights),
            hidden_states=hidden_states,
            gemm1_weights=view_as_block_major_k(w1),
            gemm2_weights=view_as_block_major_k(w2),
            num_experts=global_num_experts,
            top_k=topk_ids.size(1),
            n_group=None,
            topk_group=None,
            intermediate_size=self.intermediate_size_per_partition,
            local_expert_offset=self.ep_rank * self.local_num_experts,
            local_num_experts=self.local_num_experts,
            routed_scaling_factor=None,
            routing_method_type=1,  # not used
            use_shuffled_weight=True,
            weight_layout=WeightLayout.BlockMajorK,
            do_finalize=not defer,
            activation_type=activation_to_flashinfer_int(activation),
            **({"workspace_buffer": workspace} if workspace is not None else {}),
            **self.gemm1_activation_params,
        )
        if defer:
            self._run_post_gemm2_hook(
                convert_flashinfer_moe_output(
                    result,
                    do_finalize=False,
                    num_tokens=topk_ids.shape[0],
                    top_k=topk_ids.size(1),
                ),
                output,
            )
            return
        # FlashInfer's BF16 routed wrapper does not expose an output= argument.
        output.copy_(result[0] if isinstance(result, list) else result)


class TrtLlmBf16ExpertsMonolithic(TrtLlmBf16ExpertsBase, mk.FusedMoEExpertsMonolithic):
    """BF16 unquantized TRTLLM-Gen MoE kernels. Supports monolithic interface."""

    @staticmethod
    def supports_partial_expert_execution(moe_config: FusedMoEConfig) -> bool:
        return True

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        """Monolithic kernel supports no-all2all and AG/RS paths."""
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
            RoutingMethodType.DeepSeekV3,
            RoutingMethodType.Llama4,
            RoutingMethodType.Renormalize,
            RoutingMethodType.RenormalizeNaive,
            RoutingMethodType.SigmoidRenorm,
            RoutingMethodType.MiniMax2,
            RoutingMethodType.Sigmoid,
        ]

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
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        import flashinfer
        from flashinfer.fused_moe import WeightLayout

        assert self._supports_activation(activation)

        num_tokens = hidden_states.shape[0]
        hooked = self._uses_post_gemm2_hook(num_tokens)
        # The runner divides by the token count on the host, so an idle rank's
        # dummy 0-token forward has to keep the finalized (empty) form.
        defer = hooked or self.moe_config.should_defer_moe_finalize(num_tokens)

        workspace = self._get_workspace(
            hidden_states,
            do_finalize=not defer,
            quant_mode="bf16",
            hidden_size=self.hidden_dim,
            intermediate_size=self.intermediate_size_per_partition,
            num_experts=global_num_experts,
            top_k=self.topk,
            activation_type=activation_to_flashinfer_int(activation),
            use_shuffled_weight=True,
            weight_layout=int(WeightLayout.BlockMajorK),
        )

        flashinfer_output = flashinfer.fused_moe.trtllm_bf16_moe(
            routing_logits=router_logits,
            routing_bias=e_score_correction_bias,
            hidden_states=hidden_states,
            gemm1_weights=view_as_block_major_k(w1),
            gemm2_weights=view_as_block_major_k(w2),
            num_experts=global_num_experts,
            top_k=self.topk,
            n_group=num_expert_group,
            topk_group=topk_group,
            intermediate_size=self.intermediate_size_per_partition,
            local_expert_offset=self.ep_rank * self.local_num_experts,
            local_num_experts=self.local_num_experts,
            routed_scaling_factor=routed_scaling_factor,
            routing_method_type=self.routing_method_type,
            activation_type=activation_to_flashinfer_int(activation),
            tune_max_num_tokens=fi_moe_largest_bucket(self.moe_config),
            routing_replay_out=routing_replay_out,
            do_finalize=not defer,
            **({"workspace_buffer": workspace} if workspace is not None else {}),
            **self.gemm1_activation_params,
        )
        routed_output = convert_flashinfer_moe_output(
            flashinfer_output,
            do_finalize=not defer,
            num_tokens=num_tokens,
            top_k=self.topk,
        )
        if hooked:
            return self._run_post_gemm2_hook(routed_output)
        return routed_output

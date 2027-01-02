# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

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
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
    kFp8StaticTensorSym,
    kMxfp8Dynamic,
    kMxfp8Static,
)
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts


def prepare_deepseek_fp8_x_sf(x: torch.Tensor, x_sf: torch.Tensor) -> torch.Tensor:
    """Validate DeepSeek Blockwise FP8 tensors and return TRTLLM layout."""
    if x.dtype != current_platform.fp8_dtype():
        raise ValueError(
            f"DeepSeekFp8 activations must use the platform E4M3 dtype; got {x.dtype}"
        )
    if x.ndim != 2 or x.shape[1] % 128 != 0:
        raise ValueError(
            "DeepSeekFp8 activations must be [M,K] with K divisible by 128; "
            f"got {tuple(x.shape)}"
        )
    expected_shape = (x.shape[0], x.shape[1] // 128)
    if x_sf.dtype != torch.float32 or tuple(x_sf.shape) != expected_shape:
        raise ValueError(
            "DeepSeekFp8 activation scales must be FP32 [M,K/128]; "
            f"expected {expected_shape}, got dtype={x_sf.dtype}, "
            f"shape={tuple(x_sf.shape)}"
        )
    # FlashInfer TRTLLM-gen consumes [K/128,M] for DeepSeekFp8/BlockMajorK.
    return x_sf.t().contiguous()


class TrtLlmFp8ExpertsBase(TrtLlmExpertsBase):
    """Fp8 TRTLLM-Gen MoE kernels. Shared base for modular and monolithic
    interfaces.
    """

    @staticmethod
    def prepare_fp8_weights(
        layer: "RoutedExperts",
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_input_scale: torch.Tensor | None,
        w2_input_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
            prepare_fp8_moe_layer_for_fi,
        )

        return prepare_fp8_moe_layer_for_fi(
            layer=layer,
            w13=w13,
            w2=w2,
            w13_scale=w13_scale,
            w13_input_scale=w13_input_scale,
            w2_scale=w2_scale,
            w2_input_scale=w2_input_scale,
            is_trtllm=True,
        )

    kept_constants: tuple[str, ...] = (
        "_g1_alphas",
        "_g2_alphas",
        "_g1_scale_c",
        "gemm1_alpha",
        "gemm1_beta",
        "gemm1_clamp_limit",
    )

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
        if (
            moe_config.swiglu_limit is not None
            or moe_config.swiglu_alpha is not None
            or moe_config.swiglu_beta is not None
        ) and (
            (weight_key, activation_key)
            not in (
                (kMxfp8Static, kMxfp8Dynamic),
                (kFp8Static128BlockSym, kFp8Dynamic128Sym),
            )
            or moe_config.activation
            not in (
                MoEActivation.SILU,
                MoEActivation.SWIGLUOAI_UNINTERLEAVE,
            )
        ):
            return False, (
                "the TRTLLM FP8 kernels apply the SwiGLU alpha/beta/clamp "
                "parameters only for block-scaled weights with a SwiGLU "
                f"activation, but got {weight_key} and {moe_config.activation}"
            )
        num_experts = (
            moe_config.num_logical_experts
            if cls.is_monolithic()
            else moe_config.num_experts
        )
        if num_experts > 2048:
            return False, (
                "FlashInfer TRTLLM routing supports at most 2048 experts, "
                f"but got {num_experts}"
            )
        return True, None

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        super().__init__(moe_config, quant_config)

        # Per-expert SwiGLU parameters from quant_config (MXFP8 + Swiglu only).
        device = torch.accelerator.current_device_index()
        if quant_config.gemm1_alpha is not None:
            self.gemm1_alpha = torch.tensor(
                [quant_config.gemm1_alpha] * self.local_num_experts,
                dtype=torch.float32,
                device=device,
            )
        else:
            self.gemm1_alpha = None

        if quant_config.gemm1_beta is not None:
            self.gemm1_beta = torch.tensor(
                [quant_config.gemm1_beta] * self.local_num_experts,
                dtype=torch.float32,
                device=device,
            )
        else:
            self.gemm1_beta = None

        if quant_config.gemm1_clamp_limit is not None:
            self.gemm1_clamp_limit = torch.tensor(
                [quant_config.gemm1_clamp_limit] * self.local_num_experts,
                dtype=torch.float32,
                device=device,
            )
        else:
            self.gemm1_clamp_limit = None

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        """Does not support non-gated MoE (i.e. Nanotron-3-Nano)."""
        return True

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        """Supports SiLU, SwiGLU-OAI (uninterleaved), and RELU^2 non-gated."""
        return activation in [
            MoEActivation.SILU,
            MoEActivation.SWIGLUOAI_UNINTERLEAVE,
            MoEActivation.RELU2_NO_MUL,
        ]

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        """Monolithic kernel so only use with naive DP/EP and TP."""
        return (
            not moe_parallel_config.use_all2all_kernels
            or moe_parallel_config.use_ag_rs_all2all_kernels
        ) and not (
            moe_parallel_config.enable_eplb or moe_parallel_config.is_sequence_parallel
        )


class TrtLlmFp8ExpertsModular(TrtLlmFp8ExpertsBase, mk.FusedMoEExpertsModular):
    """Fp8 TRTLLM-Gen MoE kernels. Supports modular interface.

    The TRTLLM-Gen kernel skips padding rows at tile granularity, so it can
    consume the padded contiguous layout produced by DeepEP V2 or Mooncake EP V2.
    """

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.PaddedStandard

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return (
            not moe_parallel_config.use_all2all_kernels
            or moe_parallel_config.use_ag_rs_all2all_kernels
            or moe_parallel_config.use_deepep_v2_kernels
            or moe_parallel_config.use_mooncake_ep_v2_kernels
            or moe_parallel_config.use_fi_nvl_one_sided_kernels
            or moe_parallel_config.use_fi_nvl_two_sided_kernels
        )

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        """Supports Fp8 block and MXFP8."""
        SUPPORTED_W_A = [
            (kFp8Static128BlockSym, kFp8Dynamic128Sym),
            (kMxfp8Static, kMxfp8Dynamic),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        """Override to handle 4D BlockMajorK weights (E, K/bk, Mn, bk)."""
        if w1.dim() == 4:
            # BlockMajorK: (E, K/bk, Mn, bk)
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
        # The workspaces for this implementation are managed by flashinfer.
        workspace1 = (0,)
        workspace2 = (0,)
        output = (M, K)

        return (workspace1, workspace2, output)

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
    ) -> UnfinalizedMoEOutput | None:
        import flashinfer
        from flashinfer.fused_moe import Fp8QuantizationType, WeightLayout

        topk_ids = topk_ids.to(dtype=torch.int32)

        if a1q_scale is None:
            raise RuntimeError(
                "TRT-LLM FP8 experts require precomputed activation scales"
            )
        assert a1q_scale is not None

        is_mxfp8 = self.quant_config.block_shape == [1, 32]
        if is_mxfp8:
            fp8_quant_type = Fp8QuantizationType.MxFp8
            use_shuffled_weight = True
            weight_layout = WeightLayout.MajorK
            hidden_states_scale = a1q_scale
        else:
            fp8_quant_type = Fp8QuantizationType.DeepSeekFp8
            use_shuffled_weight = True
            weight_layout = WeightLayout.BlockMajorK
            hidden_states_scale = prepare_deepseek_fp8_x_sf(hidden_states, a1q_scale)

        num_tokens = hidden_states.shape[0]
        defer = self.moe_config.should_defer_moe_finalize(num_tokens)
        workspace = self._get_workspace(
            hidden_states,
            do_finalize=not defer,
            quant_mode="mxfp8" if is_mxfp8 else "fp8_block_scale",
            hidden_size=self.hidden_dim,
            intermediate_size=self.intermediate_size_per_partition,
            num_experts=global_num_experts,
            top_k=topk_ids.size(1),
            activation_type=activation_to_flashinfer_int(activation),
            use_shuffled_weight=use_shuffled_weight,
            weight_layout=int(weight_layout),
        )
        flashinfer_output = flashinfer.fused_moe.trtllm_fp8_block_scale_routed_moe(
            topk_ids=(topk_ids, topk_weights),
            routing_bias=None,
            hidden_states=hidden_states,
            hidden_states_scale=hidden_states_scale,
            gemm1_weights=w1,
            gemm1_weights_scale=self.quant_config.w1_scale,
            gemm1_alpha=self.gemm1_alpha,
            gemm1_beta=self.gemm1_beta,
            gemm1_clamp_limit=self.gemm1_clamp_limit,
            gemm2_weights=w2,
            gemm2_weights_scale=self.quant_config.w2_scale,
            num_experts=global_num_experts,
            top_k=topk_ids.size(1),
            n_group=None,
            topk_group=None,
            intermediate_size=self.intermediate_size_per_partition,
            local_expert_offset=self.ep_rank * self.local_num_experts,
            local_num_experts=self.local_num_experts,
            routed_scaling_factor=None,
            routing_method_type=1,  # not used
            use_shuffled_weight=use_shuffled_weight,
            weight_layout=weight_layout,
            fp8_quantization_type=fp8_quant_type,
            do_finalize=not defer,
            output=None if defer else output,
            tune_max_num_tokens=fi_moe_largest_bucket(self.moe_config),
            **({"workspace_buffer": workspace} if workspace is not None else {}),
        )
        if not defer:
            return None
        routed_output = convert_flashinfer_moe_output(
            flashinfer_output,
            do_finalize=False,
            num_tokens=num_tokens,
            top_k=topk_ids.size(1),
        )
        assert isinstance(routed_output, UnfinalizedMoEOutput)
        return routed_output


class TrtLlmFp8ExpertsMonolithic(TrtLlmFp8ExpertsBase, mk.FusedMoEExpertsMonolithic):
    """Fp8 TRTLLM-Gen MoE kernels. Supports monolithic interface."""

    @staticmethod
    def supports_partial_expert_execution(moe_config: FusedMoEConfig) -> bool:
        return True

    @staticmethod
    def supports_routing_replay_capture() -> bool:
        return True

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        super().__init__(moe_config, quant_config)

        # Make additional scales for per-tensor interface.
        if self.quant_config.is_per_tensor:
            w1_scale = self.quant_config.w1_scale
            assert w1_scale is not None
            a1_scale = self.quant_config.a1_scale
            assert a1_scale is not None
            w2_scale = self.quant_config.w2_scale
            assert w2_scale is not None
            a2_scale = self.quant_config.a2_scale
            assert a2_scale is not None

            self._g1_alphas = (w1_scale * a1_scale).squeeze()
            self._g2_alphas = (w2_scale * a2_scale).squeeze()
            self._g1_scale_c = (
                self._g1_alphas / self.quant_config.a2_scale
                if moe_config.is_act_and_mul
                else torch.ones_like(self._g1_alphas) / self.quant_config.a2_scale
            )

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        """Supports Fp8 per-tensor, Fp8 block, and MXFP8."""
        SUPPORTED_W_A = [
            (kFp8Static128BlockSym, kFp8Dynamic128Sym),
            (kFp8StaticTensorSym, kFp8StaticTensorSym),
            (kMxfp8Static, kMxfp8Dynamic),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A

    @staticmethod
    def _supports_router_logits_dtype(
        router_logits_dtype: torch.dtype | None,
        routing_method: RoutingMethodType,
    ) -> bool:
        return router_logits_dtype in [torch.bfloat16, torch.float32]

    @staticmethod
    def _supports_routing_method(
        routing_method: RoutingMethodType,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        """Monolithic kernels need to express router support."""
        # NOTE(dbari): TopK routing could also be enabled, but need to validate models
        # NOTE(dbari): Default is not implemented and should not be enabled until it is

        if (weight_key, activation_key) in [
            (kFp8Static128BlockSym, kFp8Dynamic128Sym),
            (kMxfp8Static, kMxfp8Dynamic),
        ]:
            # NOTE(rob): potentially allow others here. This is a conservative list.
            return routing_method in [
                RoutingMethodType.DeepSeekV3,
                RoutingMethodType.Renormalize,
                RoutingMethodType.RenormalizeNaive,
                RoutingMethodType.SigmoidRenorm,
                RoutingMethodType.Sigmoid,
                RoutingMethodType.MiniMax2,
            ]
        elif (weight_key, activation_key) == (kFp8StaticTensorSym, kFp8StaticTensorSym):
            # NOTE(dbari): as above, potentially allow others here.
            return routing_method in [
                RoutingMethodType.DeepSeekV3,
                RoutingMethodType.Llama4,
                RoutingMethodType.Renormalize,
                RoutingMethodType.RenormalizeNaive,
                RoutingMethodType.SigmoidRenorm,
                RoutingMethodType.Sigmoid,
                RoutingMethodType.MiniMax2,
            ]
        else:
            raise ValueError("Unsupported quantization scheme.")

    def supports_precomputed_routing(self) -> bool:
        return self.quant_config.block_shape is not None

    def apply_precomputed_routing(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        a1q_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        import flashinfer

        assert a1q_scale is not None
        kwargs = self._block_scale_kwargs(
            hidden_states,
            w1,
            w2,
            activation,
            a1q_scale,
            num_experts=global_num_experts,
            top_k=topk_ids.size(1),
        )
        return flashinfer.fused_moe.trtllm_fp8_block_scale_routed_moe(
            topk_ids=(topk_ids, topk_weights),
            routing_bias=None,
            n_group=None,
            topk_group=None,
            routed_scaling_factor=None,
            routing_method_type=1,  # unused: routing is precomputed
            **kwargs,
        )

    def _block_scale_kwargs(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        activation: MoEActivation,
        a1q_scale: torch.Tensor,
        num_experts: int,
        top_k: int,
    ) -> dict:
        """Arguments shared by the logits- and topk-routed block-scale calls."""
        from flashinfer.fused_moe import Fp8QuantizationType, WeightLayout

        assert activation in [
            MoEActivation.SILU,
            MoEActivation.SWIGLUOAI_UNINTERLEAVE,
            MoEActivation.RELU2_NO_MUL,
        ]
        assert self.quant_config.block_shape in [[128, 128], [1, 32]]
        is_mxfp8 = self.quant_config.block_shape == [1, 32]
        weight_layout = WeightLayout.MajorK if is_mxfp8 else WeightLayout.BlockMajorK
        kwargs = dict(
            hidden_states=hidden_states,
            hidden_states_scale=a1q_scale if is_mxfp8 else a1q_scale.t().contiguous(),
            gemm1_weights=w1,
            gemm1_weights_scale=self.quant_config.w1_scale,
            gemm1_alpha=self.gemm1_alpha,
            gemm1_beta=self.gemm1_beta,
            gemm1_clamp_limit=self.gemm1_clamp_limit,
            gemm2_weights=w2,
            gemm2_weights_scale=self.quant_config.w2_scale,
            intermediate_size=self.intermediate_size_per_partition,
            local_expert_offset=self.ep_rank * self.local_num_experts,
            num_experts=num_experts,
            top_k=top_k,
            local_num_experts=self.local_num_experts,
            use_shuffled_weight=True,
            weight_layout=weight_layout,
            fp8_quantization_type=(
                Fp8QuantizationType.MxFp8
                if is_mxfp8
                else Fp8QuantizationType.DeepSeekFp8
            ),
            tune_max_num_tokens=fi_moe_largest_bucket(self.moe_config),
        )
        if is_mxfp8 or activation == MoEActivation.RELU2_NO_MUL:
            kwargs["activation_type"] = activation_to_flashinfer_int(activation)
        workspace = self._get_workspace(
            hidden_states,
            quant_mode="mxfp8" if is_mxfp8 else "fp8_block_scale",
            hidden_size=self.hidden_dim,
            intermediate_size=self.intermediate_size_per_partition,
            num_experts=num_experts,
            top_k=top_k,
            activation_type=activation_to_flashinfer_int(activation),
            weight_layout=int(weight_layout),
        )
        if workspace is not None:
            kwargs["workspace_buffer"] = workspace
        return kwargs

    def _apply_block_scale(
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
        # grouped topk + fused topk bias parameters
        num_expert_group: int | None = None,
        e_score_correction_bias: torch.Tensor | None = None,
        routed_scaling_factor: float | None = None,
        topk_group: int | None = None,
        routing_replay_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        import flashinfer

        assert not apply_router_weight_on_input
        assert self.topk <= global_num_experts
        assert global_num_experts % 4 == 0
        # Kernel expects #experts <= #threads 512
        assert global_num_experts <= 512
        # TODO: fuse into the quant kernel.
        assert a1q_scale is not None

        kwargs = self._block_scale_kwargs(
            hidden_states,
            w1,
            w2,
            activation,
            a1q_scale,
            num_experts=global_num_experts,
            top_k=self.topk,
        )
        if self.quant_config.block_shape == [1, 32]:
            # FlashInfer expects None for non-grouped MXFP8 routing configs.
            n_group = num_expert_group or None
            selected_topk_group = topk_group or None
        else:
            assert self.topk <= 32
            n_group = num_expert_group or 0
            selected_topk_group = topk_group or 0

        kwargs.update(
            routing_logits=router_logits,
            routing_bias=e_score_correction_bias,
            n_group=n_group,
            topk_group=selected_topk_group,
            routed_scaling_factor=routed_scaling_factor,
            routing_method_type=self.routing_method_type,
            routing_replay_out=routing_replay_out,
        )
        result = flashinfer.fused_moe.trtllm_fp8_block_scale_moe(**kwargs)
        return result

    def _apply_per_tensor(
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
        # grouped topk + fused topk bias parameters
        num_expert_group: int | None = None,
        e_score_correction_bias: torch.Tensor | None = None,
        routed_scaling_factor: float | None = None,
        topk_group: int | None = None,
        routing_replay_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Delay import for non-CUDA.
        import flashinfer

        # Confirm supported activation function.
        assert activation in [MoEActivation.SILU, MoEActivation.RELU2_NO_MUL]

        activation_type = activation_to_flashinfer_int(activation)

        # Confirm Llama-4 routing is proper.
        if self.routing_method_type == RoutingMethodType.Llama4:
            assert apply_router_weight_on_input
        else:
            assert not apply_router_weight_on_input

        workspace = self._get_workspace(
            hidden_states,
            quant_mode="fp8_per_tensor",
            hidden_size=self.hidden_dim,
            intermediate_size=self.intermediate_size_per_partition,
            num_experts=global_num_experts,
            top_k=self.topk,
            activation_type=activation_type,
            use_routing_scales_on_input=apply_router_weight_on_input,
        )

        out = flashinfer.fused_moe.trtllm_fp8_per_tensor_scale_moe(
            routing_logits=router_logits,
            routing_bias=e_score_correction_bias,
            hidden_states=hidden_states,
            gemm1_weights=w1,
            output1_scales_scalar=self._g1_scale_c,
            output1_scales_gate_scalar=self._g1_alphas,
            gemm2_weights=w2,
            output2_scales_scalar=self._g2_alphas,
            num_experts=global_num_experts,
            top_k=self.topk,
            n_group=num_expert_group or 0,
            topk_group=topk_group or 0,
            intermediate_size=self.intermediate_size_per_partition,
            local_expert_offset=self.ep_rank * self.local_num_experts,
            local_num_experts=self.local_num_experts,
            routed_scaling_factor=routed_scaling_factor,
            use_routing_scales_on_input=apply_router_weight_on_input,
            routing_method_type=self.routing_method_type,
            activation_type=activation_type,
            tune_max_num_tokens=fi_moe_largest_bucket(self.moe_config),
            routing_replay_out=routing_replay_out,
            **({"workspace_buffer": workspace} if workspace is not None else {}),
        )
        return out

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
        # grouped topk + fused topk bias parameters
        num_expert_group: int | None = None,
        e_score_correction_bias: torch.Tensor | None = None,
        routed_scaling_factor: float | None = None,
        topk_group: int | None = None,
        routing_replay_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.quant_config.block_shape is not None:
            return self._apply_block_scale(
                hidden_states,
                w1,
                w2,
                router_logits,
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                apply_router_weight_on_input,
                num_expert_group=num_expert_group,
                e_score_correction_bias=e_score_correction_bias,
                routed_scaling_factor=routed_scaling_factor,
                topk_group=topk_group,
                routing_replay_out=routing_replay_out,
            )
        elif self.quant_config.is_per_tensor:
            return self._apply_per_tensor(
                hidden_states,
                w1,
                w2,
                router_logits,
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                apply_router_weight_on_input,
                num_expert_group=num_expert_group,
                e_score_correction_bias=e_score_correction_bias,
                routed_scaling_factor=routed_scaling_factor,
                routing_replay_out=routing_replay_out,
            )
        else:
            raise NotImplementedError(
                "Only per-block, per-tensor, and MXFP8 quantization are "
                f"supported in {self.__class__.__name__}."
            )

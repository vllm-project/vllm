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
    has_flashinfer_situ_activation,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
    kMxfp8Dynamic,
)
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer


class TrtLlmMxfp4ExpertsBase(TrtLlmExpertsBase):
    """MXFP4 TRTLLM-Gen MoE kernels. Shared base for modular and monolithic."""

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
        num_experts = w13_weight.shape[0]
        intermediate_size = w2_weight.shape[2] * 2
        hidden_size = w13_weight.shape[2] * 2

        sf_block_size = 32  # mxfp4 block size

        cache_permute_indices: dict[torch.Size, torch.Tensor] = {}
        from flashinfer.fp4_quantization import nvfp4_block_scale_interleave
        from flashinfer.fused_moe.core import get_w2_permute_indices_with_cache

        w13_weight = w13_weight.data
        w2_weight = w2_weight.data
        w13_weight_scale = w13_weight_scale.data
        w2_weight_scale = w2_weight_scale.data
        if w13_bias is not None:
            w13_bias = w13_bias.data.to(torch.float32)
        if w2_bias is not None:
            w2_bias = w2_bias.data.to(torch.float32)

        # Non-gated activations (relu2) have no gate rows to swap.
        if w13_weight.shape[1] == 2 * intermediate_size:
            # Swap w1/w3 and interleave to match TRTLLM SwiGLU convention.
            # Standard loading gives contiguous [w1/gate, w3/up].
            # TRTLLM kernel expects interleaved [w3_0, w1_0, w3_1, w1_1, ...].
            w1_weight = w13_weight[:, :intermediate_size, :]
            w3_weight = w13_weight[:, intermediate_size:, :]
            w13_weight = torch.stack([w3_weight, w1_weight], dim=2).reshape(
                w13_weight.shape
            )

            w1_scale = w13_weight_scale[:, :intermediate_size, :]
            w3_scale = w13_weight_scale[:, intermediate_size:, :]
            w13_weight_scale = torch.stack([w3_scale, w1_scale], dim=2).reshape(
                w13_weight_scale.shape
            )

            if w13_bias is not None:
                b1 = w13_bias[:, :intermediate_size]
                b3 = w13_bias[:, intermediate_size:]
                w13_bias = torch.stack([b3, b1], dim=2).reshape(w13_bias.shape)

        # Shuffle weights and scaling factors for transposed mma output.
        # Permute indices depend only on shape (cached by torch.Size),
        # so compute once and apply to all experts via batched indexing.
        epilogue_tile_m = 128

        # w13 weight permute
        w13_perm = get_w2_permute_indices_with_cache(
            cache_permute_indices,
            w13_weight[0].view(torch.uint8),
            epilogue_tile_m,
        ).to(w13_weight.device)
        w13_weight = w13_weight.view(torch.uint8)[:, w13_perm].contiguous()

        # w13 scale permute + interleave
        w13_sf_perm = get_w2_permute_indices_with_cache(
            cache_permute_indices,
            w13_weight_scale[0].view(torch.uint8),
            epilogue_tile_m,
            num_elts_per_sf=16,
        ).to(w13_weight_scale.device)
        w13_s = w13_weight_scale.view(torch.uint8)[:, w13_sf_perm].contiguous()
        E, N_s, K_s = w13_s.shape
        w13_weight_scale = (
            nvfp4_block_scale_interleave(w13_s.reshape(E * N_s, K_s))
            .reshape(num_experts, N_s, hidden_size // sf_block_size)
            .view(torch.float8_e4m3fn)
        )

        # w2 weight permute
        w2_perm = get_w2_permute_indices_with_cache(
            cache_permute_indices,
            w2_weight[0].view(torch.uint8),
            epilogue_tile_m,
        ).to(w2_weight.device)
        w2_weight = w2_weight.view(torch.uint8)[:, w2_perm].contiguous()

        # w2 scale permute + interleave
        w2_sf_perm = get_w2_permute_indices_with_cache(
            cache_permute_indices,
            w2_weight_scale[0].view(torch.uint8),
            epilogue_tile_m,
            num_elts_per_sf=16,
        ).to(w2_weight_scale.device)
        w2_s = w2_weight_scale.view(torch.uint8)[:, w2_sf_perm].contiguous()
        E2, N2_s, K2_s = w2_s.shape
        w2_weight_scale = (
            nvfp4_block_scale_interleave(w2_s.reshape(E2 * N2_s, K2_s))
            .reshape(num_experts, hidden_size, intermediate_size // sf_block_size)
            .view(torch.float8_e4m3fn)
        )

        # w13 bias permute
        if w13_bias is not None:
            w13_b_perm = get_w2_permute_indices_with_cache(
                cache_permute_indices,
                w13_bias[0].reshape(-1, 1),
                epilogue_tile_m,
            ).to(w13_bias.device)
            w13_bias = w13_bias.reshape(num_experts, -1, 1)[:, w13_b_perm].reshape(
                num_experts, -1
            )

        # w2 bias permute
        if w2_bias is not None:
            w2_b_perm = get_w2_permute_indices_with_cache(
                cache_permute_indices,
                w2_bias[0].reshape(-1, 1),
                epilogue_tile_m,
            ).to(w2_bias.device)
            w2_bias = w2_bias.reshape(num_experts, -1, 1)[:, w2_b_perm].reshape(
                num_experts, -1
            )

        return (
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )

    kept_constants: tuple[str, ...] = ("gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit")

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        **kwargs,
    ):
        super().__init__(moe_config, quant_config)
        self.hidden_dim_unpadded = (
            moe_config.hidden_dim_unpadded or moe_config.hidden_dim
        )

        # MXFP4-specific TRTLLM parameters from quant_config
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

        # SITU (SituGLU) TRTLLM-Gen kernel computes
        #   left  = alpha * tanh(x0 / alpha) * sigmoid(x0)   # gate (x0)
        #   right = beta  * tanh(x1 / beta)                  # up   (x1)
        # which matches vLLM's situ_and_mul with (beta, linear_beta), so map
        # situ beta -> gatedActAlpha (gemm1_alpha) and situ linear_beta ->
        # gatedActBeta (gemm1_beta). Both must be > 0.
        if moe_config.activation == MoEActivation.SITU:
            situ_beta = moe_config.activation_situ_beta
            situ_linear_beta = moe_config.activation_situ_linear_beta
            assert situ_beta is not None and situ_beta > 0, (
                "SITU requires activation_situ_beta > 0"
            )
            assert situ_linear_beta is not None and situ_linear_beta > 0, (
                "TRTLLM SiTuGlu requires activation_situ_linear_beta > 0 "
                "(the private cubin has no up-passthrough path)"
            )
            self.gemm1_alpha = torch.full(
                (self.local_num_experts,),
                float(situ_beta),
                dtype=torch.float32,
                device=device,
            )
            self.gemm1_beta = torch.full(
                (self.local_num_experts,),
                float(situ_linear_beta),
                dtype=torch.float32,
                device=device,
            )
            self.gemm1_clamp_limit = None

    @staticmethod
    def _supports_current_device() -> bool:
        p = current_platform
        return p.is_cuda() and p.is_device_capability_family(100) and has_flashinfer()

    def output_hidden_dim(self, hidden_dim: int) -> int:
        return self.hidden_dim_unpadded

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        if activation == MoEActivation.SITU:
            return has_flashinfer_situ_activation()
        return activation in (
            MoEActivation.SWIGLUOAI,
            MoEActivation.SILU,
            MoEActivation.RELU2_NO_MUL,
        )

    @staticmethod
    def _flashinfer_activation_type(activation: MoEActivation) -> int:
        return activation_to_flashinfer_int(activation)

    @property
    def expects_unquantized_inputs(self) -> bool:
        return False


class TrtLlmMxfp4ExpertsMonolithic(
    TrtLlmMxfp4ExpertsBase, mk.FusedMoEExpertsMonolithic
):
    """Monolithic version of the MXFP4 TRTLLM kernel (router + experts).
    Wraps flashinfer.trtllm_fp4_block_scale_moe().
    """

    @staticmethod
    def supports_partial_expert_execution(moe_config: FusedMoEConfig) -> bool:
        return True

    @staticmethod
    def supports_routing_replay_capture() -> bool:
        return True

    @staticmethod
    def _supports_expert_bias() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        SUPPORTED_W_A = [
            (kMxfp4Static, None),
            (kMxfp4Static, kMxfp8Dynamic),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A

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
            RoutingMethodType.DeepSeekV3,
            RoutingMethodType.Renormalize,
            RoutingMethodType.RenormalizeNaive,
        ]

    @staticmethod
    def _supports_router_logits_dtype(
        router_logits_dtype: torch.dtype | None,
        routing_method: RoutingMethodType,
    ) -> bool:
        # Kernel converts to bfloat16 internally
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
        # grouped topk + fused topk bias parameters
        num_expert_group: int | None = None,
        e_score_correction_bias: torch.Tensor | None = None,
        routed_scaling_factor: float | None = None,
        topk_group: int | None = None,
        routing_replay_out: torch.Tensor | None = None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        from flashinfer import trtllm_fp4_block_scale_moe

        if a1q_scale is not None:
            x_quant = hidden_states
            x_scale = a1q_scale.view(torch.float8_e4m3fn)
        else:
            assert hidden_states.dtype == torch.bfloat16
            x_quant = hidden_states
            x_scale = None
        num_tokens = hidden_states.shape[0]
        defer = self.moe_config.should_defer_moe_finalize(num_tokens)
        workspace = self._get_workspace(
            hidden_states,
            do_finalize=not defer,
            quant_mode="mxfp4_mxfp8" if a1q_scale is not None else "mxfp4_bf16",
            hidden_size=self.hidden_dim,
            intermediate_size=self.intermediate_size_per_partition,
            num_experts=global_num_experts,
            top_k=self.topk,
            activation_type=self._flashinfer_activation_type(activation),
            valid_hidden_size=self.hidden_dim_unpadded,
            valid_intermediate_size=(
                self.moe_config.intermediate_size_per_partition_unpadded
            ),
        )
        finalized_output = None
        if not defer:
            finalized_output = torch.empty(
                *hidden_states.shape[:-1],
                self.hidden_dim_unpadded,
                dtype=torch.bfloat16,
                device=hidden_states.device,
            )

        flashinfer_output = trtllm_fp4_block_scale_moe(
            routing_logits=router_logits,
            routing_bias=e_score_correction_bias,
            hidden_states=x_quant,
            hidden_states_scale=x_scale,
            gemm1_weights=w1,
            gemm1_weights_scale=self.w1_scale,
            gemm1_bias=self.w1_bias,
            gemm1_alpha=self.gemm1_alpha,
            gemm1_beta=self.gemm1_beta,
            gemm1_clamp_limit=self.gemm1_clamp_limit,
            gemm2_weights=w2,
            gemm2_weights_scale=self.w2_scale,
            gemm2_bias=self.w2_bias,
            output1_scale_scalar=None,
            output1_scale_gate_scalar=None,
            output2_scale_scalar=None,
            num_experts=global_num_experts,
            top_k=self.topk,
            n_group=(num_expert_group or 0),
            topk_group=(topk_group or 0),
            intermediate_size=self.intermediate_size_per_partition,
            local_expert_offset=self.ep_rank * self.local_num_experts,
            local_num_experts=self.local_num_experts,
            routed_scaling_factor=routed_scaling_factor,
            routing_method_type=self.routing_method_type,
            do_finalize=not defer,
            activation_type=self._flashinfer_activation_type(activation),
            tune_max_num_tokens=fi_moe_largest_bucket(self.moe_config),
            output=finalized_output,
            routing_replay_out=routing_replay_out,
            **({"workspace_buffer": workspace} if workspace is not None else {}),
        )
        routed_output = convert_flashinfer_moe_output(
            flashinfer_output,
            do_finalize=not defer,
            num_tokens=num_tokens,
            top_k=self.topk,
            finalized_output=finalized_output,
        )
        return routed_output


class TrtLlmMxfp4ExpertsModularBase(TrtLlmMxfp4ExpertsBase, mk.FusedMoEExpertsModular):
    """Modular base version of the MXFP4 TRTLLM kernel (just the experts).
    Wraps flashinfer.trtllm_fp4_block_scale_routed_moe().

    The TRTLLM-Gen kernel skips padding rows (topk_ids == -1), so every
    subclass consumes the padded contiguous layout DeepEP v2 produces.
    """

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.PaddedStandard

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        **kwargs,
    ):
        super().__init__(moe_config, quant_config, **kwargs)
        # Each launch permutes into its own buffer, so a chunked call finalizes.
        moe_config.limit_deferred_moe_finalize(
            self._max_supported_tokens(self.topk, moe_config.num_experts)
        )

    @staticmethod
    def _supports_expert_bias() -> bool:
        return True

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        return True

    @staticmethod
    def _supports_routing_method(
        routing_method: RoutingMethodType,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        # Modular kernel handles only the expert computation;
        # routing is done externally, so accept any routing method.
        return True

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
        # The workspaces for this implementation are managed by flashinfer.
        workspace1 = (0,)
        workspace2 = (0,)
        output = (M, self.hidden_dim_unpadded)
        return (workspace1, workspace2, output)

    def _max_supported_tokens(self, top_k: int, global_num_experts: int) -> int:
        """Max tokens per kernel call before the batched-GEMM grid overflows.

        The TRTLLM-Gen batched GEMM launches a static grid whose batch (Y)
        dimension is `getMaxNumCtasInBatchDim(num_tokens, top_k, num_experts,
        tileTokensDim)` and must stay <= 65535. Solving that for num_tokens
        with the smallest tile the kernel may pick (tileTokensDim=8, the runner
        default) gives a bound that is safe regardless of the tactic selected.
        Without it, large batches (e.g. Kimi-K3 top_k=16, EP16 profiling with
        131072 gathered tokens) overflow the grid and the GEMM launch fails.
        """
        MAX_GRID_Y = 65535
        MIN_TILE_TOKENS_DIM = 8
        max_tokens = (MAX_GRID_Y - global_num_experts) * MIN_TILE_TOKENS_DIM // top_k
        return max(1, min(300000, max_tokens))

    def _invoke_kernel(
        self,
        output: torch.Tensor | None,
        x_quant: torch.Tensor,
        x_scale: torch.Tensor | None,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        local_num_experts: int,
        local_expert_offset: int,
        topk: int,
    ) -> UnfinalizedMoEOutput | None:
        """Finalize into `output`, or stop after GEMM2 when it is None."""
        from flashinfer import trtllm_fp4_block_scale_routed_moe

        workspace = self._get_workspace(
            x_quant,
            do_finalize=output is not None,
            quant_mode="mxfp4_mxfp8" if x_scale is not None else "mxfp4_bf16",
            hidden_size=self.hidden_dim,
            intermediate_size=self.intermediate_size_per_partition,
            num_experts=global_num_experts,
            top_k=topk,
            activation_type=self._flashinfer_activation_type(activation),
            valid_hidden_size=self.hidden_dim_unpadded,
            valid_intermediate_size=(
                self.moe_config.intermediate_size_per_partition_unpadded
            ),
        )

        flashinfer_output = trtllm_fp4_block_scale_routed_moe(
            topk_ids=(topk_ids, topk_weights),
            routing_bias=None,
            hidden_states=x_quant,
            hidden_states_scale=x_scale,
            gemm1_weights=w1,
            gemm1_weights_scale=self.w1_scale,
            gemm1_bias=self.w1_bias,
            gemm1_alpha=self.gemm1_alpha,
            gemm1_beta=self.gemm1_beta,
            gemm1_clamp_limit=self.gemm1_clamp_limit,
            gemm2_weights=w2,
            gemm2_weights_scale=self.w2_scale,
            gemm2_bias=self.w2_bias,
            output1_scale_scalar=None,
            output1_scale_gate_scalar=None,
            output2_scale_scalar=None,
            num_experts=global_num_experts,
            top_k=topk,
            n_group=None,
            topk_group=None,
            intermediate_size=self.intermediate_size_per_partition,
            local_expert_offset=local_expert_offset,
            local_num_experts=local_num_experts,
            routed_scaling_factor=None,
            # Modular kernel receives pre-routed tokens, so routing is already
            # done. Use Renormalize as a safe default the TRTLLM kernel supports.
            routing_method_type=RoutingMethodType.Renormalize,
            do_finalize=output is not None,
            enable_pdl=True,
            activation_type=self._flashinfer_activation_type(activation),
            output=output,
            tune_max_num_tokens=fi_moe_largest_bucket(self.moe_config),
            **({"workspace_buffer": workspace} if workspace is not None else {}),
        )
        if output is not None:
            return None
        routed_output = convert_flashinfer_moe_output(
            flashinfer_output,
            do_finalize=False,
            num_tokens=x_quant.shape[0],
            top_k=topk,
        )
        assert isinstance(routed_output, UnfinalizedMoEOutput)
        return routed_output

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
        topk_ids = topk_ids.to(dtype=torch.int32)

        topk = topk_ids.size(-1)
        local_num_experts = w1.size(0)
        local_expert_offset = self.moe_config.ep_rank * local_num_experts

        if a1q_scale is not None:
            x_quant = hidden_states
            x_scale = a1q_scale.view(torch.float8_e4m3fn)
        else:
            assert hidden_states.dtype == torch.bfloat16
            x_quant = hidden_states
            x_scale = None

        assert self.w1_scale is not None
        assert self.w2_scale is not None

        # Chunk tokens so the batched-GEMM grid stays within CUDA limits. Each
        # launch permutes into its own buffer, so only a run that fits in one
        # launch can leave the top-k reduction to a deferring consumer.
        M = x_quant.size(0)
        chunk_size = self._max_supported_tokens(topk, global_num_experts)
        hooked = self._uses_post_gemm2_hook(M)
        defer = (
            not hooked
            and chunk_size >= M
            and self.moe_config.should_defer_moe_finalize(M)
        )
        unfinalized: UnfinalizedMoEOutput | None = None
        for start in range(0, M, chunk_size):
            end = min(start + chunk_size, M)
            unfinalized = self._invoke_kernel(
                None if defer or hooked else output[start:end],
                x_quant[start:end],
                None if x_scale is None else x_scale[start:end],
                topk_ids[start:end],
                topk_weights[start:end],
                w1,
                w2,
                activation,
                global_num_experts,
                local_num_experts,
                local_expert_offset,
                topk,
            )
            if hooked:
                assert unfinalized is not None
                unfinalized.topk_ids = topk_ids[start:end]
                self._run_post_gemm2_hook(unfinalized, output[start:end])

        return None if hooked else unfinalized


class TrtLlmMxfp4ExpertsModular(TrtLlmMxfp4ExpertsModularBase):
    """Modular MXFP4 TRTLLM experts with unquantized activations."""

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        SUPPORTED_W_A = [
            (kMxfp4Static, None),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A


class TrtLlmMxfp4Mxfp8ExpertsModular(TrtLlmMxfp4ExpertsModularBase):
    """Modular MXFP4 TRTLLM experts with dynamic MXFP8 activations."""

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        SUPPORTED_W_A = [
            (kMxfp4Static, kMxfp8Dynamic),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A

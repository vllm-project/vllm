# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import contextlib

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.moe_output import (
    UnfinalizedMoEOutput,
    convert_flashinfer_moe_output,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import fi_moe_largest_bucket
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    activation_to_flashinfer_int,
    has_flashinfer_situ_activation,
    has_flashinfer_swiglustep_activation,
    quantize_nvfp4_per_token_input,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kNvfp4Dynamic,
    kNvfp4DynamicToken,
    kNvfp4Static,
)
from vllm.model_executor.utils import is_weights_pre_processed, replace_parameter
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer_trtllm_fused_moe

logger = init_logger(__name__)

NvFp4PerTokenInput = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class NvFp4PerTokenInputHandoff:
    """Hands the experts an NVFP4 per-token quantization of their input that
    was computed ahead of the MoE call (e.g. on a side stream overlapping the
    router GEMM). Each TRTLLM-Gen NVFP4 experts instance owns one."""

    def __init__(self) -> None:
        # (input, quantize(input)) while a ``provide`` block is open.
        self._entry: tuple[torch.Tensor, NvFp4PerTokenInput] | None = None

    def quantize(self, hidden_states: torch.Tensor) -> NvFp4PerTokenInput:
        """The experts' input quantization: the provided result if
        `hidden_states` is the very tensor it was computed from (same
        storage, shape, strides and dtype), a fresh one otherwise."""
        entry = self._entry
        if entry is not None:
            x = entry[0]
            if (
                x.data_ptr() == hidden_states.data_ptr()
                and x.shape == hidden_states.shape
                and x.stride() == hidden_states.stride()
                and x.dtype == hidden_states.dtype
            ):
                return entry[1]
        return quantize_nvfp4_per_token_input(hidden_states)

    @contextlib.contextmanager
    def provide(self, hidden_states: torch.Tensor, quantized: NvFp4PerTokenInput):
        """Within the block, `quantize(hidden_states)` returns `quantized`,
        which must be `quantize(hidden_states)` computed earlier. The caller
        orders its producing stream before the MoE call."""
        assert quantized[0].shape[0] == hidden_states.shape[0]
        prev = self._entry
        self._entry = (hidden_states, quantized)
        try:
            yield
        finally:
            self._entry = prev


class TrtLlmNvFp4ExpertsBase:
    """NvFp4 TRTLLM-Gen MoE kernels. Supports modular and monolithic interface."""

    # process_weights_after_loading registers them as layer parameters; quant
    # methods that skip it (Quark) keep the constructor's tensors this way
    kept_constants: tuple[str, ...] = (
        "g1_scale_c",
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
        if (
            moe_config.activation == MoEActivation.SWIGLUSTEP
            and activation_key == kNvfp4DynamicToken
        ):
            return False, "SWIGLUSTEP requires per-tensor NVFP4 activation scales"
        return mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        per_token_activation: bool = False,
    ):
        self.moe_config = moe_config
        self.quant_config = quant_config
        # Quantize the input here (deferred from prepare) to capture a per-token
        # global scale, instead of a static one.
        self.per_token_activation = per_token_activation
        if per_token_activation and moe_config.activation == MoEActivation.SWIGLUSTEP:
            raise ValueError("SWIGLUSTEP requires per-tensor NVFP4 activation scales")
        self.input_handoff = NvFp4PerTokenInputHandoff()

        self.routing_method_type = self.moe_config.routing_method
        self.topk = moe_config.experts_per_token
        self.intermediate_size_per_partition = (
            moe_config.intermediate_size_per_partition
        )
        self.hidden_dim = moe_config.hidden_dim
        self.hidden_dim_unpadded = (
            moe_config.hidden_dim_unpadded or moe_config.hidden_dim
        )
        self.local_num_experts = moe_config.num_local_experts
        self.ep_rank = moe_config.moe_parallel_config.ep_rank
        self.is_situ = moe_config.activation == MoEActivation.SITU

        self.g1_scale_c = self._compute_g1_scale_c()

        # Fall back to moe_config.swiglu_* when quant_config doesn't carry them
        # (ModelOpt NVFP4 checkpoints store these on moe_config, not quant_config).
        device = torch.accelerator.current_device_index()

        def _per_expert(val: float | None) -> torch.Tensor | None:
            if val is None:
                return None
            return torch.full(
                (self.local_num_experts,),
                float(val),
                dtype=torch.float32,
                device=device,
            )

        clamp = quant_config.gemm1_clamp_limit
        if clamp is None:
            clamp = getattr(moe_config, "swiglu_limit", None)
        alpha = quant_config.gemm1_alpha
        if alpha is None:
            alpha = getattr(moe_config, "swiglu_alpha", None)
        beta = quant_config.gemm1_beta
        if beta is None:
            beta = getattr(moe_config, "swiglu_beta", None)

        if moe_config.activation == MoEActivation.SWIGLUSTEP:
            # StepFun clamps after SiLU and accepts no alpha/beta modifiers.
            if alpha is not None or beta is not None:
                raise ValueError("SWIGLUSTEP does not support swiglu alpha/beta")
            if clamp is None:
                clamp = 7.0

        if moe_config.is_act_and_mul:
            self.gemm1_clamp_limit = _per_expert(clamp)
            self.gemm1_alpha = _per_expert(alpha)
            self.gemm1_beta = _per_expert(beta)
        else:
            self.gemm1_clamp_limit = None
            self.gemm1_alpha = None
            self.gemm1_beta = None

        # SITU (Kimi SituGLU) TRTLLM-Gen kernel computes
        # left=alpha*tanh(x0/alpha)*sigmoid(x0), right=beta*tanh(x1/beta),
        # matching vLLM's situ_and_mul, so map situ beta -> gatedActAlpha
        # (gemm1_alpha) and situ linear_beta -> gatedActBeta (gemm1_beta).
        # These operate on the dequantized gate/up, so they are NOT folded by
        # g1_alphas in process_weights_after_loading.
        if self.is_situ:
            situ_beta = moe_config.activation_situ_beta
            situ_linear_beta = moe_config.activation_situ_linear_beta
            assert situ_beta is not None and situ_beta > 0, (
                "SITU requires activation_situ_beta > 0"
            )
            assert situ_linear_beta is not None and situ_linear_beta > 0, (
                "TRTLLM SiTuGlu requires activation_situ_linear_beta > 0 "
                "(the private cubin has no up-passthrough path)"
            )
            self.gemm1_alpha = _per_expert(situ_beta)
            self.gemm1_beta = _per_expert(situ_linear_beta)
            self.gemm1_clamp_limit = None

        # Unfolded values: process_weights_after_loading reruns on weight reload.
        self._gemm1_clamp_limit_unfolded = self.gemm1_clamp_limit
        self._gemm1_beta_unfolded = self.gemm1_beta

        logger.debug_once(
            "activation=%s, gemm1_alpha=%s, gemm1_beta=%s, gemm1_clamp_limit=%s",
            moe_config.activation,
            alpha,
            beta,
            clamp,
        )

    def _compute_g1_scale_c(self) -> torch.Tensor:
        assert self.quant_config.g1_alphas is not None
        assert self.quant_config.a2_gscale is not None
        if not self.moe_config.is_act_and_mul:
            return self.quant_config.a2_gscale.clone()
        if self.is_situ:
            # SITU applies its nonlinear activation after g1_alphas, so only
            # the output quantization factor belongs in g1_scale_c.
            return self.quant_config.a2_gscale.clone()

        # g1_alphas = a13_scale * w13_scale_2
        # a2_gscale = 1 / a2_scale
        # g1_scale_c = a13_scale * w13_scale_2 / a2_scale
        return self.quant_config.g1_alphas * self.quant_config.a2_gscale

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if not is_weights_pre_processed():
            layer.w13_weight_scale_2.data.mul_(layer.w13_input_scale)
            layer.w2_weight_scale_2.data.mul_(layer.w2_input_scale)
        # Recompute g1_scale_c since g1_alphas was just fused in-place.
        # Register as a layer parameter so EPLB rearranges it alongside
        # other expert weights.
        replace_parameter(layer, "g1_scale_c", self._compute_g1_scale_c())
        self.g1_scale_c = layer.g1_scale_c

        # Pre-fold the per-expert g1_alphas (= output1_scale_gate_scalar)
        # division so the TRTLLM kernel receives the raw-GEMM-space clamp
        # directly. Fold from the unfolded value, since g1_alphas changes when
        # weights are reloaded. Register on the layer so EPLB rearranges it
        # alongside the other expert tensors.
        # SITU alpha/beta act on the dequantized gate/up (tanh clamps), not the
        # raw GEMM1 accumulator, so they are registered as-is without the
        # g1_alphas fold used by the SwiGLU-OAI clamp/beta below.
        clamp_limit = self._gemm1_clamp_limit_unfolded
        if clamp_limit is not None and not self.is_situ:
            gemm1_clamp_limit = clamp_limit / self.quant_config.g1_alphas
            replace_parameter(layer, "gemm1_clamp_limit", gemm1_clamp_limit)
            self.gemm1_clamp_limit = layer.gemm1_clamp_limit

        # beta shifts the raw GEMM1 accumulator, so fold by g1_alphas like the
        # clamp limit. alpha is applied to the dequantized gate, so it stays
        # raw. Register both on the layer so EPLB rearranges them with the
        # other per-expert tensors.
        beta = self._gemm1_beta_unfolded
        if beta is not None:
            gemm1_beta = beta if self.is_situ else beta / self.quant_config.g1_alphas
            replace_parameter(layer, "gemm1_beta", gemm1_beta)
            self.gemm1_beta = layer.gemm1_beta

        if self.gemm1_alpha is not None:
            replace_parameter(layer, "gemm1_alpha", self.gemm1_alpha)
            self.gemm1_alpha = layer.gemm1_alpha

    @staticmethod
    def _supports_current_device() -> bool:
        """Supports only Blackwell-family GPUs."""
        p = current_platform
        return (
            p.is_cuda()
            and p.is_device_capability_family(100)
            and has_flashinfer_trtllm_fused_moe()
        )

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        """Supports non-gated MoE (i.e. Nemotron-Nano)."""
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        """Supports Nvfp4 quantization."""
        return weight_key == kNvfp4Static and activation_key in (
            kNvfp4Dynamic,
            kNvfp4DynamicToken,
        )

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        """Supports SITU only when the installed FlashInfer exposes it."""
        if activation == MoEActivation.SITU:
            return has_flashinfer_situ_activation()
        if activation == MoEActivation.SWIGLUSTEP:
            return has_flashinfer_swiglustep_activation()
        return activation in [
            MoEActivation.SILU,
            MoEActivation.RELU2_NO_MUL,
            MoEActivation.GELU,
            MoEActivation.GELU_TANH,
            MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        ]

    @staticmethod
    def _supports_shape(hidden_dim: int) -> bool:
        # Weights are zero-padded to 256-alignment at load time and the MoE
        # runner pads activations via _maybe_pad_hidden_states, so any
        # hidden_dim is accepted.
        # NOTE: non-256-aligned dims will trigger a warning log and may
        # cause performance degradation due to activation slicing.
        return True

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @property
    def expects_unquantized_inputs(self) -> bool:
        return self.per_token_activation

    def _get_chunk_size(self) -> int:
        MAX_GRID_Y = 65535
        MAX_TILE_TOKENS_DIM = 128

        def _calc_max_supported_tokens(top_k: int, num_experts: int) -> int:
            """Calculates the max number of supported tokens, so the CUDA grid.Y limit
            won't be reached.
            Based on getMaxNumCtasInBatchDim function in flashinfer's TRTLLM MoE runner:
            https://github.com/flashinfer-ai/flashinfer/blob/719ee23fd82cb220d51ad118ca60198718f6c9d1/include/flashinfer/trtllm/fused_moe/runner.h#L97
            Which given numTokens, topK, numExperts, tileTokensDim calculates maxNumCtas
            which is used as the CUDA grid.Y dimension, which we want to
            be <= MAX_GRID_Y. Solving for numTokens gives the formula below.
            """
            return (
                num_experts + (MAX_GRID_Y - num_experts + 1) * MAX_TILE_TOKENS_DIM - 1
            ) // top_k

        # Using 305k or more causes IMA error in the kernel, so limit to 300k.
        return min(
            300000, _calc_max_supported_tokens(self.topk, self.moe_config.num_experts)
        )


class TrtLlmNvFp4ExpertsModular(TrtLlmNvFp4ExpertsBase, mk.FusedMoEExpertsModular):
    """Modular version of the implementation (just the experts).

    The TRTLLM-Gen kernel skips padding rows (topk_ids == -1), so it consumes
    the padded contiguous layout DeepEP v2 produces.
    """

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.PaddedStandard

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        per_token_activation: bool = False,
    ):
        super().__init__(moe_config, quant_config, per_token_activation)
        # Each launch permutes into its own buffer, so a chunked call finalizes.
        moe_config.limit_deferred_moe_finalize(self._get_chunk_size())

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        """The modular implementation supports all parallel configs."""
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
        # The workspaces for this implementation are managed by flashinfer.
        workspace1 = (0,)
        workspace2 = (0,)

        # Per-token inputs are unpacked; otherwise each byte holds two FP4 values.
        assert self.hidden_dim == (K if self.expects_unquantized_inputs else K * 2)
        output = (M, self.hidden_dim)

        return (workspace1, workspace2, output)

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def _invoke_kernel(
        self,
        output: torch.Tensor | None,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        a1q_scale: torch.Tensor | None,
    ) -> UnfinalizedMoEOutput | None:
        """Finalize into `output`, or stop after GEMM2 when it is None."""
        import flashinfer

        assert self.quant_config.w1_scale is not None
        assert self.quant_config.w2_scale is not None

        # Per-token: input is unquantized, quantize it here. Otherwise it was
        # already quantized in prepare() with the static global scale.
        if self.expects_unquantized_inputs:
            hidden_states, block_scale, per_token_scale = self.input_handoff.quantize(
                hidden_states
            )
        else:
            block_scale, per_token_scale = a1q_scale, None
        output1_scale_gate_scalar = self.quant_config.g1_alphas
        # With output=None the caller consumes the UnfinalizedMoEOutput itself.
        defer = output is not None and self._uses_post_gemm2_hook(topk_ids.shape[0])

        # Invoke kernel.
        flashinfer_output = flashinfer.fused_moe.trtllm_fp4_block_scale_routed_moe(
            topk_ids=(topk_ids, topk_weights),
            routing_bias=None,
            hidden_states=hidden_states,
            hidden_states_scale=block_scale.view(torch.float8_e4m3fn).reshape(
                *hidden_states.shape[:-1], -1
            ),
            gemm1_weights=w1,
            gemm1_weights_scale=self.quant_config.w1_scale.view(torch.float8_e4m3fn),
            gemm1_bias=None,
            gemm1_alpha=self.gemm1_alpha,
            gemm1_beta=self.gemm1_beta,
            gemm1_clamp_limit=self.gemm1_clamp_limit,
            gemm2_weights=w2,
            gemm2_weights_scale=self.quant_config.w2_scale.view(torch.float8_e4m3fn),
            gemm2_bias=None,
            output1_scale_scalar=self.g1_scale_c,
            output1_scale_gate_scalar=output1_scale_gate_scalar,
            output2_scale_scalar=self.quant_config.g2_alphas,
            num_experts=global_num_experts,
            top_k=self.topk,
            n_group=0,
            topk_group=0,
            intermediate_size=self.intermediate_size_per_partition,
            local_expert_offset=self.ep_rank * self.local_num_experts,
            local_num_experts=self.local_num_experts,
            routed_scaling_factor=None,
            routing_method_type=1,  # not used
            do_finalize=output is not None and not defer,
            activation_type=activation_to_flashinfer_int(activation),
            per_token_scale=per_token_scale,
            output=None if defer else output,
            tune_max_num_tokens=min(
                fi_moe_largest_bucket(self.moe_config), self._get_chunk_size()
            ),
        )
        if output is not None and not defer:
            return None
        routed_output = convert_flashinfer_moe_output(
            flashinfer_output,
            do_finalize=False,
            num_tokens=hidden_states.shape[0],
            top_k=self.topk,
        )
        assert isinstance(routed_output, UnfinalizedMoEOutput)
        routed_output.topk_ids = topk_ids
        if defer:
            self._run_post_gemm2_hook(routed_output, output)
            return None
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
        assert self._supports_activation(activation)
        # Per-token defers input quant to _invoke_kernel, so a1q_scale is None.
        assert a1q_scale is not None or self.expects_unquantized_inputs

        # DeepEP produces int64 indexes.
        topk_ids = topk_ids.to(dtype=torch.int32)

        M = hidden_states.shape[0]
        chunk_size = self._get_chunk_size()

        if chunk_size >= M:
            # Each launch permutes into its own buffer, so only a run that fits
            # in one launch can leave the top-k reduction to a deferring
            # consumer.
            defer = (
                self.post_gemm2_hook is None
                and self.moe_config.should_defer_moe_finalize(M)
            )
            return self._invoke_kernel(
                None if defer else output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                a1q_scale,
            )
        else:
            for start in range(0, M, chunk_size):
                end = min(start + chunk_size, M)
                self._invoke_kernel(
                    output[start:end],
                    hidden_states[start:end],
                    w1,
                    w2,
                    topk_weights[start:end],
                    topk_ids[start:end],
                    activation,
                    global_num_experts,
                    None if a1q_scale is None else a1q_scale[start:end],
                )
        return None


class TrtLlmNvFp4ExpertsMonolithic(
    TrtLlmNvFp4ExpertsBase, mk.FusedMoEExpertsMonolithic
):
    """Monolithic version of the kernel (router + experts)."""

    # Whether `post_gemm2_hook` reads each route's expert id.
    include_topk_ids: bool = False

    @staticmethod
    def supports_partial_expert_execution(moe_config: FusedMoEConfig) -> bool:
        return True

    @staticmethod
    def supports_routing_replay_capture() -> bool:
        return True

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        """The modular implementation should be used for the Dp/Ep or EPLB case."""
        return (
            not moe_parallel_config.use_all2all_kernels
            and not moe_parallel_config.enable_eplb
        )

    @staticmethod
    def _supports_routing_method(
        routing_method_type: RoutingMethodType,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        # NOTE(rob): this is a conservative list.
        return routing_method_type in [
            RoutingMethodType.DeepSeekV3,
            RoutingMethodType.Renormalize,
            RoutingMethodType.RenormalizeNaive,
            RoutingMethodType.Llama4,
            RoutingMethodType.SigmoidRenorm,
            RoutingMethodType.Sigmoid,
            RoutingMethodType.MiniMax2,
        ]

    @staticmethod
    def _supports_router_logits_dtype(
        router_logits_dtype: torch.dtype | None,
        routing_method: RoutingMethodType,
    ) -> bool:
        return router_logits_dtype in [torch.bfloat16, torch.float32]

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
        import flashinfer

        assert self._supports_activation(activation)
        assert a1q_scale is not None or self.expects_unquantized_inputs
        assert self.quant_config.w1_scale is not None
        assert self.quant_config.w2_scale is not None
        assert (
            apply_router_weight_on_input
            and self.routing_method_type == RoutingMethodType.Llama4
        ) or (
            not apply_router_weight_on_input
            and self.routing_method_type != RoutingMethodType.Llama4
        )

        # Per-token: input is unquantized, quantize it here (see modular apply).
        if self.expects_unquantized_inputs:
            hidden_states, block_scale, per_token_scale = self.input_handoff.quantize(
                hidden_states
            )
        else:
            block_scale, per_token_scale = a1q_scale, None

        output1_scale_gate_scalar = self.quant_config.g1_alphas

        num_tokens = hidden_states.shape[0]
        hooked = self._uses_post_gemm2_hook(num_tokens)
        include_topk_ids = hooked and self.include_topk_ids
        if include_topk_ids and routing_replay_out is None:
            routing_replay_out = torch.empty(
                (num_tokens, self.topk), dtype=torch.int16, device=hidden_states.device
            )
        # The runner divides by the token count on the host, so an idle rank's
        # dummy 0-token forward has to keep the finalized (empty) form.
        defer = hooked or self.moe_config.should_defer_moe_finalize(num_tokens)

        # Invoke kernel.
        # NOTE: Activation padding and output
        # truncation are handled by the MoE runner's
        flashinfer_output = flashinfer.fused_moe.trtllm_fp4_block_scale_moe(
            routing_logits=router_logits,
            routing_bias=e_score_correction_bias,
            hidden_states=hidden_states,
            hidden_states_scale=block_scale.view(torch.float8_e4m3fn).reshape(
                *hidden_states.shape[:-1], -1
            ),
            gemm1_weights=w1,
            gemm1_weights_scale=self.quant_config.w1_scale.view(torch.float8_e4m3fn),
            gemm1_bias=None,
            gemm1_alpha=self.gemm1_alpha,
            gemm1_beta=self.gemm1_beta,
            gemm1_clamp_limit=self.gemm1_clamp_limit,
            gemm2_weights=w2,
            gemm2_weights_scale=self.quant_config.w2_scale.view(torch.float8_e4m3fn),
            gemm2_bias=None,
            output1_scale_scalar=self.g1_scale_c,
            output1_scale_gate_scalar=output1_scale_gate_scalar,
            output2_scale_scalar=self.quant_config.g2_alphas,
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
            activation_type=activation_to_flashinfer_int(activation),
            per_token_scale=per_token_scale,
            tune_max_num_tokens=fi_moe_largest_bucket(self.moe_config),
            routing_replay_out=routing_replay_out,
        )
        routed_output = convert_flashinfer_moe_output(
            flashinfer_output,
            do_finalize=not defer,
            num_tokens=num_tokens,
            top_k=self.topk,
        )
        if include_topk_ids:
            assert isinstance(routed_output, UnfinalizedMoEOutput)
            assert routing_replay_out is not None
            routed_output.topk_ids = routing_replay_out[:num_tokens]
        if hooked:
            return self._run_post_gemm2_hook(routed_output)
        return routed_output

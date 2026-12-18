# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer CuTe-DSL FP8 MoE experts for Hopper (SM90).

FP8 (E4M3) with per-token dynamic activation scales and per-output-channel
weight scales, e.g. `--quantization online --quantization-config
'{"moe": "fp8_per_channel"}'`, and the SiLU or GeGLU-tanh activation. A call
runs FlashInfer's `moe_sort` (routing index maps), then
`sm90_fp8_contiguous_gather_grouped_gemm_act_fusion` (token gather, FP8 grouped
GEMM, the activation, then a per-row FP8 quantization of the activated
intermediate) and `sm90_fp8_contiguous_grouped_gemm_finalize_fusion` (FP8
grouped GEMM that applies the router weights and adds every route into the
output). The routes are added with atomics, so for top-k > 1 the output is not
bitwise reproducible. The weights are repacked once at load time into the
kernels' 32-row up/gate interleave (`prepare_fp8_weights`).
"""

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    interleave_w13_up_gate_for_flashinfer_cutedsl_sm90,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8DynamicTokenSym,
    kFp8StaticChannelSym,
)
from vllm.platforms import current_platform
from vllm.utils.flashinfer import (
    flashinfer_cute_dsl_moe_sort,
    flashinfer_sm90_fp8_gather_grouped_gemm_act_fusion,
    flashinfer_sm90_fp8_grouped_gemm_finalize_fusion,
    has_flashinfer_cutedsl_moe_fp8_sm90,
)

# FlashInfer `ActivationType` member per vLLM activation.
_KERNEL_ACTIVATION: dict[MoEActivation, str] = {
    MoEActivation.SILU: "Swiglu",
    MoEActivation.GELU_TANH: "GegluTanh",
}
# Rows per tile of moe_sort's routing maps, which both FP8 kernels consume.
_MOE_SORT_TILE = 128
# GEMM1 holds one row of the activated intermediate in registers.
_MAX_INTERMEDIATE_SIZE = 16384
# GEMM2 keeps the whole-K weight tile resident for K <= 512 and then supports at
# most 64 column groups of two 128-wide N tiles.
_MAX_RESIDENT_K = 512
_MAX_HIDDEN_RESIDENT = 64 * 2 * 128


def _unsupported_shape(moe_config: FusedMoEConfig) -> str | None:
    """Shape limits of the two FP8 kernels for this layer (the kernels also
    check every call, including the 32-bit index bounds that depend on the
    number of tokens)."""
    hidden = moe_config.hidden_dim
    inter = moe_config.intermediate_size_per_partition
    if (
        moe_config.hidden_dim_unpadded != hidden
        or moe_config.intermediate_size_per_partition_unpadded != inter
    ):
        # The weight and activation scales would include the padding.
        return "padded hidden or intermediate sizes"
    if hidden % 16 != 0:
        return f"hidden size {hidden} (must be a multiple of 16)"
    if inter % 32 != 0 or inter > _MAX_INTERMEDIATE_SIZE:
        return (
            f"intermediate size per partition {inter} (must be a multiple of "
            f"32 and at most {_MAX_INTERMEDIATE_SIZE})"
        )
    if inter <= _MAX_RESIDENT_K and hidden > _MAX_HIDDEN_RESIDENT:
        return (
            f"hidden size {hidden} with intermediate size per partition {inter} "
            f"(at most {_MAX_HIDDEN_RESIDENT} when it is <= {_MAX_RESIDENT_K})"
        )
    return None


class FlashInferCuteDSLSm90Fp8Experts(mk.FusedMoEExpertsModular):
    """FP8 MoE experts (per-token activations, per-channel weights) on
    FlashInfer's SM90 CuTe-DSL kernels.

    Tensor parallelism only (no expert parallelism, data parallelism or
    all2all), SiLU or GeGLU-tanh without alpha, beta or a clamp limit, no
    expert biases. The kernels apply the top-k weights and reduce into the
    output.
    """

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        super().__init__(moe_config=moe_config, quant_config=quant_config)
        assert quant_config.per_act_token_quant and quant_config.per_out_ch_quant, (
            "FlashInferCuteDSLSm90Fp8Experts needs per-token activation and "
            "per-channel weight scales"
        )
        if (
            quant_config.gemm1_alpha is not None
            or quant_config.gemm1_beta is not None
            or quant_config.gemm1_clamp_limit is not None
        ):
            raise ValueError(
                "FlashInferCuteDSLSm90Fp8Experts computes plain SiLU or "
                "GeGLU-tanh and does not support gemm1 alpha, beta or clamp limit"
            )
        from flashinfer.fused_moe.core import ActivationType

        self.topk = moe_config.experts_per_token
        self.local_num_experts = moe_config.num_local_experts
        self.kernel_activation_type = int(
            getattr(ActivationType, _KERNEL_ACTIVATION[moe_config.activation])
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
            cls, moe_config, weight_key, activation_key, activation_format
        )
        if not supported:
            return False, reason
        if moe_config.in_dtype != torch.bfloat16:
            return False, f"kernel does not support {moe_config.in_dtype} activations"
        if moe_config.has_bias:
            return False, "kernel does not support expert biases"
        if (
            moe_config.activation == MoEActivation.SILU
            and moe_config.swiglu_limit is not None
        ):
            return False, "kernel does not support SiLU with a clamp limit"
        if moe_config.num_local_experts != moe_config.num_experts:
            return False, "kernel needs every expert on each rank"
        if reason := _unsupported_shape(moe_config):
            return False, f"kernel does not support {reason}"
        return True, None

    @staticmethod
    def prepare_fp8_weights(
        layer: torch.nn.Module,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_input_scale: torch.Tensor | None,
        w2_input_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Repack `[gate; up]` w13 and its per-row scales into the kernels'
        32-row up/gate interleave; w2 and its scales keep their layout."""
        assert w13_input_scale is None and w2_input_scale is None, (
            "FlashInferCuteDSLSm90Fp8Experts uses dynamic activation scales"
        )
        w13 = interleave_w13_up_gate_for_flashinfer_cutedsl_sm90(
            w13.view(torch.uint8)
        ).view(w13.dtype)
        num_experts, rows = w13_scale.shape[:2]
        w13_scale = interleave_w13_up_gate_for_flashinfer_cutedsl_sm90(
            w13_scale.reshape(num_experts, rows, 1)
        ).view(w13_scale.shape)
        return w13, w2, w13_scale, w2_scale

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        p = current_platform
        return (
            p.is_cuda()
            and p.is_device_capability_family(90)
            and has_flashinfer_cutedsl_moe_fp8_sm90()
        )

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) == (
            kFp8StaticChannelSym,
            kFp8DynamicTokenSym,
        )

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in _KERNEL_ACTIVATION

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        # Tensor parallelism only: every rank sees all tokens and all experts.
        return (
            not moe_parallel_config.use_ep
            and moe_parallel_config.dp_size == 1
            and moe_parallel_config.pcp_size == 1
            and not moe_parallel_config.is_sequence_parallel
            and not moe_parallel_config.use_all2all_kernels
        )

    @staticmethod
    def _supports_shape(hidden_dim: int) -> bool:
        return hidden_dim % 16 == 0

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
        # The FlashInfer ops allocate their intermediate buffers.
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
        workspace13: torch.Tensor | None,
        workspace2: torch.Tensor | None,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool | None,
    ):
        assert hidden_states.dtype == torch.float8_e4m3fn and a1q_scale is not None
        assert expert_map is None and activation == self.moe_config.activation
        w1_scale, w2_scale = self.w1_scale, self.w2_scale
        assert w1_scale is not None and w2_scale is not None
        if apply_router_weight_on_input:
            # The weights are already applied to the input (top-1 only).
            token_final_scales = torch.ones_like(topk_weights, dtype=torch.float32)
        else:
            # GEMM2 needs contiguous weights; a router may return a view.
            token_final_scales = topk_weights.to(torch.float32).contiguous()
        (
            tile_idx_to_expert_idx,
            tile_idx_to_mn_limit,
            _expanded_idx_to_permuted_idx,
            permuted_idx_to_expanded_idx,
            _total_num_padded_tokens,
            num_non_exiting_tiles,
        ) = flashinfer_cute_dsl_moe_sort(
            topk_ids.to(torch.int32),
            token_final_scales,
            num_experts=global_num_experts,
            top_k=self.topk,
            local_expert_offset=0,
            num_local_experts=self.local_num_experts,
            tile_tokens_dim=_MOE_SORT_TILE,
        )
        routing_maps = (
            tile_idx_to_expert_idx,
            tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx,
            num_non_exiting_tiles,
        )
        # moe_sort's capacity for any routing of these tokens, in 128-row tiles
        permuted_rows = permuted_idx_to_expanded_idx.numel()
        a2 = torch.empty(
            (permuted_rows, w2.shape[2]),
            dtype=torch.float8_e4m3fn,
            device=hidden_states.device,
        )
        a2_row_scale = torch.empty(
            (permuted_rows,), dtype=torch.float32, device=hidden_states.device
        )
        num_experts = w1.shape[0]
        flashinfer_sm90_fp8_gather_grouped_gemm_act_fusion(
            hidden_states,
            a1q_scale.view(-1),
            w1,
            w1_scale.view(num_experts, -1),
            *routing_maps,
            a2,
            a2_row_scale,
            topk=self.topk,
            activation_type=self.kernel_activation_type,
        )
        flashinfer_sm90_fp8_grouped_gemm_finalize_fusion(
            a2,
            w2,
            *routing_maps,
            token_final_scales,
            output,
            a_scale=a2_row_scale,
            w2_scale=w2_scale.view(num_experts, -1),
            topk=self.topk,
        )

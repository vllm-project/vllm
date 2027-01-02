# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoonEP experts: grouped GEMM over MoonEP's expert-grouped activations.

MoonEP dispatch delivers tokens already contiguous per weight row
(`[NvS, H]` in `cu_seqlens[2 * epn]` segment order), so the expert
compute is three grouped GEMMs over those segments with no
permute/unpermute:

    gate = grouped_mm(x, w_gate[2 * epn])    # [NvS, I]
    up   = grouped_mm(x, w_up[2 * epn])      # [NvS, I]
    act  = silu(gate) * up * route_weight    # route weights applied here
    out  = grouped_mm(act, w_down[2 * epn])  # [NvS, H]

Rows `[0, epn)` are this rank's own experts and rows `[epn, 2 * epn)`
the redundant-expert prefetch slots that `MoonEPPrepareAndFinalize` fills
before `apply` runs. Empty segments (including unused prefetch slots) are
skipped by the grouped GEMM.

Weight layout: MoonEP's `prefetch_weight` takes each projection as its own
contiguous tensor, so gate and up are separate tensors rather than vLLM's
interleaved `[E, 2I, H]` `w13`. The layer's `w13_weight`/`w2_weight` are
the gate/down views of prefetch slot set 0; the per-slot-set
`MoonEPExpertWeights` are picked up from the layer in
`process_weights_after_loading` and shared with
`MoonEPPrepareAndFinalize` via `post_init_setup`. `apply` reads the
calling microbatch's slot set, so it ignores the `w1`/`w2` it is passed.
"""

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.moonep import (
    MoonEPExpertWeights,
    select_slot_set,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.platforms import current_platform


def moonep_grouped_gemm(
    a: torch.Tensor,
    w: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """`out[seg_g] = a[seg_g] @ w[g].T` for each `cu_seqlens` segment.

    Args:
        a: `[NvS, K]` activations in segment order.
        w: `[G, N, K]` weights (vLLM `[E, N, K]` convention).
        cu_seqlens: `[G]` int32 cumulative segment end offsets.

    Returns:
        `[NvS, N]`; rows past `cu_seqlens[-1]` are zero-filled.

    """
    return torch._grouped_mm(a, w.transpose(1, 2), offs=cu_seqlens)


class MoonEPExperts(mk.FusedMoEExpertsModular):
    """Grouped-GEMM experts over MoonEP's `[NvS, H]` layout (BF16)."""

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
    ):
        super().__init__(moe_config, quant_config, max_num_tokens, num_dispatchers)
        assert quant_config.quant_dtype is None, (
            "MoonEPExperts supports unquantized BF16 only"
        )
        if (
            quant_config.gemm1_alpha is not None
            or quant_config.gemm1_beta is not None
            or quant_config.gemm1_clamp_limit is not None
        ):
            raise NotImplementedError(
                "MoonEPExperts implements plain silu(gate) * up only; SwiGLU "
                "variants with alpha/beta/clamp parameters are not supported"
            )
        self._expert_weights: tuple[MoonEPExpertWeights, ...] | None = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # The per-slot-set gate/up/down compute views built by
        # convert_to_unquantized_kernel_format; MoonEPPrepareAndFinalize
        # reads them from here (post_init_setup) for weight prefetch.
        weights = getattr(layer, "_moonep_expert_weights", None)
        assert weights is not None, (
            "MoonEPExperts requires the layer to carry _moonep_expert_weights "
            "(set by convert_to_unquantized_kernel_format)"
        )
        self._expert_weights = weights

    @property
    def expert_weights(self) -> tuple[MoonEPExpertWeights, ...] | None:
        return self._expert_weights

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return current_platform.is_cuda()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        # EPLB rearranges the named expert parameters as local_num_experts
        # rows, which does not understand the [2 * epn] compute views.
        return (
            moe_parallel_config.use_moonep_kernels
            and not moe_parallel_config.enable_eplb
        )

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return weight_key is None and activation_key is None

    def supports_expert_map(self) -> bool:
        # MoonEP's planner maps global expert ids to local rows itself.
        return False

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        # a1 is [NvS, H] in segment order, not token-major, so the base
        # implementation's topk_ids/a1 row-count check does not apply.
        assert a1.dim() == 2 and w1.dim() == 3 and w2.dim() == 3
        num_rows, intermediate, hidden = w1.shape  # [2 * epn, I, H]
        assert a1.size(1) == hidden
        return num_rows, a1.size(0), intermediate, hidden, topk_ids.size(1)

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
        # M is NvS. torch._grouped_mm allocates its own outputs, so no
        # workspaces are needed.
        return ((0,), (0,), (M, K))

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
        # expert_map is ignored: MoonEP dispatches on global expert ids and
        # its planner addresses the [2 * epn] compute rows directly.
        assert activation == MoEActivation.SILU
        assert self._expert_weights is not None, (
            "process_weights_after_loading() not called"
        )
        assert expert_tokens_meta is not None
        # The slot set prepare() just prefetched this microbatch's
        # redundant experts into.
        weights = select_slot_set(self._expert_weights)
        # MoonEPPrepareAndFinalize returns route weights in NvS order as the
        # dispatched topk_weights, and per-row segment lengths as
        # expert_tokens_meta.
        route_weights_nvs = topk_weights
        assert route_weights_nvs.dim() == 1
        cu_seqlens = torch.cumsum(
            expert_tokens_meta.expert_num_tokens, dim=0, dtype=torch.int32
        )

        assert cu_seqlens.numel() == weights.gate.size(0)

        gate = moonep_grouped_gemm(hidden_states, weights.gate, cu_seqlens)
        up = moonep_grouped_gemm(hidden_states, weights.up, cu_seqlens)
        act = torch.nn.functional.silu(gate)
        act.mul_(up)
        if not apply_router_weight_on_input:
            # Input-weighted routing (top-1, e.g. Llama 4) was already
            # applied to the activations by prepare(), before dispatch.
            act.mul_(route_weights_nvs.to(act.dtype).unsqueeze(-1))
        # Padding rows past the last segment come out zero-filled.
        output.copy_(moonep_grouped_gemm(act, weights.down, cu_seqlens))

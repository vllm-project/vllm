# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL MXFP8 x MXFP8 routed-expert bridge for GLM-5.4 EP8.

Wraps the standalone ``amd_kernels.moe.mxfp8_h6144_i2048_e32_top8``
package (local E32, top8 router over its own 32 experts) as a vLLM
expert kernel under expert parallelism:

vLLM has already computed the global-256 top8 routing and, for DP+EP
``allgather_reducescatter``, all-gathered the tokens and global expert ids
onto every rank.  This bridge passes the global ids and the expert map to
the package's sparse local-slot MXFP8 chain: the sort and masked-reduce
kernels map global ids to local 0..31 ids and drop non-local slots before
GEMM work, then sum the valid weighted slots in place into ``[N, H]`` BF16.
The vLLM MoE finalize (TopKWeightAndReduceNoOP + AgRs reduce-scatter) then
sums the per-rank partial results and slices each rank's own tokens.  The
shared expert stays in vLLM's separate MXFP8 shared linear.

The package's own global/local-32 router is intentionally not used here;
routing must remain the model's global 256-expert router for EP8 to be
correct.
"""

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.mxfp8_emulation_moe import (
    Mxfp8TritonExpertsBase,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.platforms import current_platform


def prepare_mxfp8_moe_weights_for_amd_kernels(
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Permute row-major MXFP8 expert weights/scales into package layouts."""
    from amd_kernels.moe.mxfp8_h6144_i2048_e32_top8.layout import (
        w13_layout,
        w13_scale_layout,
        w2_layout,
        w2_scale_layout,
    )

    for name, t, shape in (
        ("w13", w13, (32, 4096, 6144)),
        ("w2", w2, (32, 6144, 2048)),
        ("w13_scale", w13_scale, (32, 4096, 6144 // 32)),
        ("w2_scale", w2_scale, (32, 6144, 2048 // 32)),
    ):
        if tuple(t.shape) != shape:
            raise ValueError(
                f"amd_kernels MXFP8 MoE needs {name} shape {shape}, "
                f"got {tuple(t.shape)}"
            )
    w13_p = w13_layout(w13.view(torch.uint8).contiguous())
    w2_p = w2_layout(w2.view(torch.uint8).contiguous())
    w13_s = w13_scale_layout(w13_scale.view(torch.uint8).contiguous())
    w2_s = w2_scale_layout(w2_scale.view(torch.uint8).contiguous())
    return w13_p, w2_p, w13_s, w2_s


class _PackageWeights:
    __slots__ = ("w13", "w13_scale", "w2", "w2_scale")

    def __init__(self, w13, w13_scale, w2, w2_scale):
        self.w13 = w13
        self.w13_scale = w13_scale
        self.w2 = w2
        self.w2_scale = w2_scale


class AmdKernelsMxfp8Experts(Mxfp8TritonExpertsBase):
    """GLM-5.4 EP8 wrapper around the E32-local MXFP8 FlyDSL MoE package."""

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ) -> None:
        super().__init__(moe_config, quant_config)

    @property
    def quant_dtype(self):
        return self.quant_config.quant_dtype

    @property
    def block_shape(self) -> list[int] | None:
        return self.quant_config.block_shape

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    @staticmethod
    def _supports_current_device() -> bool:
        return current_platform.is_rocm() and current_platform.supports_mx()

    @staticmethod
    def _supports_parallel_config(moe_parallel_config) -> bool:
        return True

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_batch_invariance() -> bool:
        return True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        # w1/w2 are in the package's 6D/7D byte layouts, so the generic
        # 3D-shape extraction does not apply.
        e_local = w1.shape[0]
        k = a1.size(-1)
        n = 4096  # 2 * intermediate_size (2048)
        m = a1.size(0) if a1.dim() == 2 else a1.size(1)
        return e_local, m, n, k, topk_ids.size(-1)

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
        # The FlyDSL chain allocates its own sort/partial buffers; only the
        # final [M, H] output shape matters to the modular kernel.
        return (M, 1), (M, 1), (M, K)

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
        if activation != MoEActivation.SILU:
            raise ValueError(
                f"amd_kernels MXFP8 MoE supports only standard Silu, got {activation}"
            )
        if apply_router_weight_on_input:
            raise ValueError(
                "amd_kernels MXFP8 MoE does not support apply_router_weight_on_input"
            )
        n = hidden_states.shape[0]
        if n == 0:
            output.zero_()
            return None
        from amd_kernels.moe.mxfp8_h6144_i2048_e32_top8 import mxfp8_moe_local

        pre_quant = hidden_states.dtype == torch.uint8 and a1q_scale is not None
        if pre_quant:
            xq_all = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
            xs_all = a1q_scale if a1q_scale.is_contiguous() else a1q_scale.contiguous()
            x = xq_all
        else:
            x = hidden_states
            if x.dtype != torch.bfloat16:
                x = x.to(torch.bfloat16)
            if not x.is_contiguous():
                x = x.contiguous()

        # The package maps global ids through expert_map inside its sort and
        # reduce kernels and drops non-local slots, so there is no separate
        # id-map launch and no dummy-slot GEMM work.
        pkg_w = _PackageWeights(w1, self.w1_scale_val, w2, self.w2_scale_val)
        weights = (
            topk_weights
            if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
            else topk_weights.float().contiguous()
        )
        # The package's FlyDSL launch args and partial buffer sizes are int32;
        # vLLM DP+EP AgRs can gather >32k tokens in one profile/capture step,
        # so run the chain in bounded token chunks (the package is warmed for
        # sizes up to 8192).
        max_chunk = 4096
        direct_out = output.dtype == torch.bfloat16 and output.is_contiguous()
        for start in range(0, n, max_chunk):
            end = min(start + max_chunk, n)
            out_slice = output[start:end]
            xq_kw = (
                {"x_quant": (xq_all[start:end], xs_all[start:end])}
                if pre_quant
                else {}
            )
            if direct_out:
                mxfp8_moe_local(
                    x[start:end],
                    pkg_w,
                    topk_weights=weights[start:end],
                    topk_ids=topk_ids[start:end],
                    expert_map=expert_map,
                    out=out_slice,
                    **xq_kw,
                )
            else:
                out = mxfp8_moe_local(
                    x[start:end],
                    pkg_w,
                    topk_weights=weights[start:end],
                    topk_ids=topk_ids[start:end],
                    expert_map=expert_map,
                    **xq_kw,
                )
                out_slice.copy_(out.to(output.dtype))
        return None

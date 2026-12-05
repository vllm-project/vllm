# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import lru_cache

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterMxfp4Experts,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEExperts
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.triton_utils import tl, triton

from ..nvidia.moe import ErgoMoE as _ErgoMoE

logger = init_logger(__name__)


@triton.jit
def _map_rank_local_expert_ids(
    topk_ids_ptr,
    expert_map_ptr,
    out_ptr,
    num_routes,
    num_experts,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    is_route = offsets < num_routes
    ids = tl.load(topk_ids_ptr + offsets, mask=is_route, other=-1)
    local_ids = tl.load(
        expert_map_ptr + ids,
        mask=is_route & (ids >= 0) & (ids < num_experts),
        other=-1,
    )
    tl.store(out_ptr + offsets, local_ids.to(tl.int32), mask=is_route)


@lru_cache(maxsize=1)
def _amd_kernels_relu2_norm_experts():
    try:
        from amd_kernels.moe import mxfp4_relu2_norm_h8192_i4096_e32_top8
    except ImportError:
        return None
    return mxfp4_relu2_norm_h8192_i4096_e32_top8


class ErgoMoE(_ErgoMoE):
    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        quant_method = self.experts.routed_experts.quant_method
        moe_kernel = getattr(quant_method, "moe_kernel", None)
        if moe_kernel is not None:
            experts = moe_kernel.fused_experts
            if (
                isinstance(experts, AiterMxfp4Experts)
                and experts.moe_config.qat_activation_key == kMxfp8Dynamic
            ):
                experts.fused_relu2_post_gemm2 = self._try_fused_relu2_rmsnorm

    def _supports_experts(self, experts: FusedMoEExperts) -> bool:
        if isinstance(experts, AiterMxfp4Experts):
            if self.tp_experts:
                raise NotImplementedError(
                    "Ergo's AITER MXFP4 experts must use expert parallelism "
                    "when serving on multiple ranks."
                )
            return True
        return super()._supports_experts(experts)

    @property
    def _expert_slot_map(self) -> torch.Tensor | None:
        # AITER's kernel consumes a mask. The norm takes rank-local slot IDs.
        return self.experts.routed_experts._expert_map

    def _try_fused_relu2_rmsnorm(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w1_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> bool:
        package = _amd_kernels_relu2_norm_experts()
        if package is None:
            return False
        host = package.host
        num_tokens, top_k = topk_ids.shape
        num_experts = w1.shape[0]
        norm_scale = self.experts.routed_experts.expert_output_norm_scale
        if not (
            1 <= num_tokens <= host.MAX_TOKENS
            and 1 <= num_experts <= host.NE_MAX
            and top_k == host.TOPK
            and hidden_states.shape == output.shape == (num_tokens, host.H)
            and w1.shape[1:] == (host.I, host.H // 2)
            and w2.shape == (num_experts, host.H, host.I // 2)
            and hidden_states.is_contiguous()
            and topk_weights.shape == topk_ids.shape
            and topk_weights.dtype == torch.float32
            and topk_weights.is_contiguous()
            and output.dtype == torch.bfloat16
            and output.is_contiguous()
            and norm_scale.shape == (num_experts, host.H)
            and norm_scale.dtype == torch.float32
            and norm_scale.is_contiguous()
        ):
            return False

        local_map = self._expert_slot_map
        if local_map is None:
            local_ids = topk_ids.to(dtype=torch.int32).contiguous()
        else:
            local_ids = torch.empty(
                topk_ids.shape, device=topk_ids.device, dtype=torch.int32
            )
            num_routes = topk_ids.numel()
            block_size = 1024
            _map_rank_local_expert_ids[(triton.cdiv(num_routes, block_size),)](
                topk_ids.contiguous(),
                local_map,
                local_ids,
                num_routes,
                local_map.numel(),
                BLOCK=block_size,
            )

        weights = package.ExpertWeights.from_shuffled(w1, w1_scale, w2, w2_scale)
        logger.info_once("Using MXFP4 ReLU² experts with fused RMSNorm (amd-kernels).")
        package.mxfp4_experts(
            hidden_states,
            None,
            weights,
            topk_weights,
            local_ids,
            norm_scale,
            self.eps,
            out=output,
        )
        return True

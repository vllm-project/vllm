# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode path of a softmax top-k MoE block with a gated shared expert and
W4A16 routed experts on CDNA3 (gfx942).

For up to `MAX_TOKENS` tokens a layer runs one GEMM for the router, the
shared gate_up and the shared expert gate, one `moe_decode_tail_cdna` launch
(top-k, shared expert SiLU, down projection and gate) and the two expert
GEMMs, the second accumulating onto the shared output. That replaces the
top-k, the shared expert's SiLU, down GEMM and gate, the zero fill of the
routed output and the shared + routed add of the generic path.
"""

from typing import TYPE_CHECKING, Any, cast

import torch

from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.utils import (
    dispatch_unquantized_gemm,
    maybe_pad_weight_avoid_cache_aliasing,
)
from vllm.model_executor.utils import refill_derived

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

logger = init_logger(__name__)

MAX_TOKENS = 32
NUM_EXPERTS = (256, 512)
MAX_TOP_K = 16
MAX_SHARED_INTERMEDIATE = 512


def _fp16_unquantized(layer: Any, cls: type[LinearBase]) -> bool:
    return (
        isinstance(layer, cls)
        and isinstance(layer.quant_method, UnquantizedLinearMethod)
        and getattr(layer, "bias", None) is None
        and layer.weight.dtype == torch.float16
    )


class CdnaMoEDecodeTail:
    def __init__(self, runner: "MoERunner", shared: Any):
        self.runner = runner
        self.shared = shared
        # Set once the routed experts kernel exists, after weight loading.
        self.enabled = False
        self._w_fused: torch.Tensor | None = None
        self._no_weights: torch.Tensor | None = None

    @staticmethod
    def maybe_create(runner: "MoERunner") -> "CdnaMoEDecodeTail | None":
        """The tail for a runner whose layer it can serve, judged from the
        configuration; the routed experts are checked after loading."""
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
            FusedTopKRouter,
        )
        from vllm.platforms.rocm import on_gfx942

        if not (
            on_gfx942()
            and hasattr(torch.ops._rocm_C, "moe_decode_tail_cdna")
            # LoRA wraps the shared expert's layers, which the tail bypasses.
            and get_current_vllm_config().lora_config is None
        ):
            return None
        shared: Any = (
            runner.shared_experts._layer if runner.shared_experts is not None else None
        )
        router, cfg = runner.router, runner.moe_config
        expert_gate: Any = getattr(shared, "expert_gate", None)
        ok = (
            type(router) is FusedTopKRouter
            and router.scoring_func == "softmax"
            and router.global_num_experts in NUM_EXPERTS
            and router.top_k <= MAX_TOP_K
            and _fp16_unquantized(runner.gate, ReplicatedLinear)
            and not runner._fse_fuse_gate
            and _fp16_unquantized(
                getattr(shared, "gate_up_proj", None), MergedColumnParallelLinear
            )
            and _fp16_unquantized(getattr(shared, "down_proj", None), RowParallelLinear)
            and _fp16_unquantized(expert_gate, ReplicatedLinear)
            and expert_gate.weight.shape[0] == 1
            and shared.down_proj.weight.shape[1] <= MAX_SHARED_INTERMEDIATE
            and not cfg.is_sequence_parallel
            and cfg.dp_size == 1
            and cfg.pcp_size == 1
            and not cfg.use_ep
            and not cfg.moe_parallel_config.enable_eplb
            and runner.routed_scaling_factor == 1.0
            and runner.routed_input_transform is None
            and runner.routed_output_transform is None
        )
        return CdnaMoEDecodeTail(runner, shared) if ok else None

    def process_weights_after_loading(self) -> None:
        """Enables the tail if the routed experts suit it, and stacks the
        router, shared gate_up and shared gate weights, zero-padded to a
        multiple of 16 rows, so one GEMM computes all three (refilled in place
        on a reload)."""
        from vllm.model_executor.layers.fused_moe.experts.cdna_w4a16_moe import (
            CdnaWNA16Experts,
        )

        routed = self.runner.routed_experts
        kernel = routed.quant_method.moe_kernel
        self.enabled = (
            kernel is not None
            and isinstance(kernel.fused_experts, CdnaWNA16Experts)
            and not kernel.output_is_reduced()
            and routed.expert_map is None
            and not routed.apply_router_weight_on_input
        )
        if not self.enabled:
            return
        gate: Any = self.runner.gate
        router_weight = cast(torch.Tensor, gate.weight)
        rows = [
            router_weight,
            self.shared.gate_up_proj.weight,
            self.shared.expert_gate.weight,
        ]
        num_rows = sum(w.shape[0] for w in rows)
        rows.append(router_weight.new_zeros(-num_rows % 16, router_weight.shape[1]))
        refill_derived(
            self,
            "_w_fused",
            maybe_pad_weight_avoid_cache_aliasing(torch.cat(rows)),
        )
        self._no_weights = torch.empty(
            0, dtype=torch.float32, device=router_weight.device
        )
        logger.info_once("Using the CDNA3 MoE decode tail.")

    def supports(self, x: torch.Tensor) -> bool:
        return (
            0 < x.shape[0] <= MAX_TOKENS
            and x.dtype == torch.float16
            and x.is_contiguous()
            and self.runner.router.capture_fn is None
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Shared + routed output of the layer, before the TP all-reduce."""
        from vllm.model_executor.layers.fused_moe.experts.cdna_w4a16_moe import (
            _block_size_m,
            _identity_routing,
        )

        runner, shared = self.runner, self.shared
        routed = runner.routed_experts
        kernel = routed.quant_method.moe_kernel
        assert kernel is not None
        experts = kernel.fused_experts
        router = runner.router
        M, top_k = x.shape[0], router.top_k
        rows = M * top_k
        num_experts = router.global_num_experts

        assert self._w_fused is not None and self._no_weights is not None
        y = dispatch_unquantized_gemm()(runner.gate, x, self._w_fused, None)
        logits, gate_up = y[:, :num_experts], y[:, num_experts:]
        out = torch.empty_like(x)
        topk_w = torch.empty(M, top_k, dtype=torch.float32, device=x.device)
        topk_ids = torch.empty(M, top_k, dtype=torch.int32, device=x.device)
        torch.ops._rocm_C.moe_decode_tail_cdna(
            logits,
            gate_up,
            shared.down_proj.weight,
            out,
            topk_w,
            topk_ids,
            router.renormalize,
        )

        block_size_m = _block_size_m(M)
        if block_size_m == 1:
            sorted_ids, num_post_pad = _identity_routing(rows, x.device)
            expert_ids = topk_ids.view(-1)
        else:
            sorted_ids, expert_ids, num_post_pad = moe_align_block_size(
                topk_ids, block_size_m, num_experts
            )
        n = routed.w2_weight.size(1) * 32
        act = torch.empty(rows, n, dtype=x.dtype, device=x.device)
        ops = torch.ops._rocm_C
        ops.moe_w4_gemm_cdna(
            x,
            act,
            routed.w13_weight,
            experts.w1_scale,
            self._no_weights,
            sorted_ids,
            expert_ids,
            num_post_pad,
            top_k,
            0,
            block_size_m,
            True,
        )
        # Accumulates the weighted top-k sum on top of the shared output.
        ops.moe_w4_gemm_cdna(
            act,
            out,
            routed.w2_weight,
            experts.w2_scale,
            topk_w.view(-1),
            sorted_ids,
            expert_ids,
            num_post_pad,
            1,
            top_k,
            block_size_m,
            False,
        )
        return out

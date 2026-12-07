# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Int4-weight MoE experts with a WMMA prefill GEMM for RDNA3/RDNA3.5 (gfx11).

From `RDNA3_INT4_PREFILL_MIN_TOKENS` tokens, `moe_w4a16_prefill_rdna3` runs
both expert GEMMs in place of the Triton `fused_moe_kernel_gptq_awq`. It
reads the same tensors (uint8, two codes per byte, optional nibble-packed zero
points), keeps fp16/bf16 activations with fp32 accumulation, and consumes the
same `moe_align_block_size` routing with 64-row blocks. The experts are
selected with `--moe-backend rdna3_int4`.

Smaller batches and unsupported configurations fall back to the Triton
kernels on the same tensors, so the experts accept everything
`TritonWNA16Experts` accepts.
"""

import functools

import torch

import vllm._custom_ops as ops
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
    TritonWNA16Experts,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.platforms import current_platform

# moe_align_block_size block size the prefill kernel consumes.
RDNA3_INT4_PREFILL_BLOCK_M = 64
# Per-layer sweep on gfx1151 (Qwen3.6-35B-A3B fp16 and Qwen3.8-Flash-Next bf16
# MoE shapes) against the best Triton config: 1.3x from 16 tokens, 1.8x at
# 1024 and 2.3-6.7x at 4096-8192. Below 16 tokens the Triton kernels are used.
RDNA3_INT4_PREFILL_MIN_TOKENS = 16


@functools.cache
def rdna3_int4_prefill_kernel_available() -> bool:
    """Whether the int4 MoE prefill GEMM is built and the GPU is gfx11."""
    if not current_platform.is_rocm():
        return False

    from vllm.platforms.rocm import on_gfx11

    return (
        on_gfx11()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "moe_w4a16_prefill_rdna3")
    )


class Rdna3Int4Experts(TritonWNA16Experts):
    """Triton WNA16 experts with an int4 WMMA prefill GEMM on gfx11."""

    @staticmethod
    def _supports_current_device() -> bool:
        return rdna3_int4_prefill_kernel_available()

    def _use_prefill_kernel(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
    ) -> bool:
        if hidden_states.size(0) < RDNA3_INT4_PREFILL_MIN_TOKENS:
            return False
        if not self.quant_config.use_int4_w4a16 or self.quant_dtype is not None:
            return False
        if not rdna3_int4_prefill_kernel_available():
            return False
        if self._lora_context is not None:
            return False
        if self._uses_post_gemm2_hook(hidden_states.size(0)):
            return False
        if hidden_states.dtype not in (torch.float16, torch.bfloat16):
            return False
        if not hidden_states.is_contiguous():
            return False
        if self.w1_scale is None or self.w2_scale is None:
            return False
        if (
            self.w1_scale.dtype != hidden_states.dtype
            or self.w2_scale.dtype != hidden_states.dtype
        ):
            return False
        if self.block_shape is None:
            return False
        # Power-of-two groups of at least 32 values, N a multiple of 64 and K
        # a multiple of the group in both GEMMs.
        group = self.block_shape[1]
        if group < 32 or group & (group - 1):
            return False
        gemms = ((w1.size(1), w1.size(2) * 2), (w2.size(1), w2.size(2) * 2))
        return all(n % 64 == 0 and k % group == 0 for n, k in gemms)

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
        if not self._use_prefill_kernel(hidden_states, w1, w2):
            super().apply(
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                a2_scale,
                workspace13,
                workspace2,
                expert_tokens_meta,
                apply_router_weight_on_input,
            )
            return

        assert self.w1_scale is not None and self.w2_scale is not None
        E, num_tokens, N, K, top_k = self.moe_problem_size(
            hidden_states, w1, w2, topk_ids
        )
        if global_num_experts == -1:
            global_num_experts = E
        rows = num_tokens * top_k

        # Same buffers as the Triton path: gate_up output and the top-k rows
        # of the down GEMM share workspace2.
        gate_up_out = _resize_cache(workspace2, (rows, N))
        act_out = _resize_cache(
            workspace13, (rows, self.adjust_N_for_activation(N, activation))
        )
        down_out = _resize_cache(workspace2, (num_tokens, top_k, K))

        # Include fused shared-expert rows while preserving EP remapping.
        num_align_experts = w1.size(0) if expert_map is None else global_num_experts
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids, RDNA3_INT4_PREFILL_BLOCK_M, num_align_experts, expert_map
        )

        ops.moe_w4a16_prefill_rdna3(
            gate_up_out,
            hidden_states,
            w1,
            self.w1_scale,
            self.quant_config.w1_zp,
            None,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            rows,
            top_k,
            False,
        )
        self.activation(activation, act_out, gate_up_out)
        ops.moe_w4a16_prefill_rdna3(
            down_out.view(rows, K),
            act_out,
            w2,
            self.w2_scale,
            self.quant_config.w2_zp,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            rows,
            1,
            not apply_router_weight_on_input,
        )
        self.moe_sum(down_out, output)

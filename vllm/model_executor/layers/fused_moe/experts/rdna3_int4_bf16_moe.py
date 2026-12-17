# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Int4-weight MoE experts with a WMMA GEMM for RDNA3.5 (gfx1151).

From `RDNA3_INT4_BF16_MIN_TOKENS` tokens, `moe_w4a16_prefill_rdna3` runs both
expert GEMMs in place of the Triton `fused_moe_kernel_gptq_awq`. It reads the
same tensors (uint8, two codes per byte, optional nibble-packed zero points),
keeps fp16/bf16 activations with fp32 accumulation, and consumes the same
`moe_align_block_size` routing with 64-row blocks. Smaller batches run the
Triton kernels on the same tensors.

The kernel is tuned and tested on gfx1151 only. The WNA16 oracle selects these
experts there for the layers the kernel can run (see
`_rdna3_int4_bf16_incompatibility_reason` in `oracle/int_wna16.py`) that
`rdna_hybrid` does not take; `--moe-backend rdna3_int4_bf16` forces them.

The oracle decides before the weights exist. On a layer's first forward the
loaded tensors are checked once more; a layer the kernel cannot run after all
keeps the Triton kernels for every batch size, and a warning says so.
"""

import functools

import torch

import vllm._custom_ops as ops
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
    TritonWNA16Experts,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kInt4Static,
    kInt4Static32,
    kInt4Static32Asym,
    kInt4StaticAsym,
)
from vllm.platforms import current_platform

logger = init_logger(__name__)

# moe_align_block_size block size the kernel consumes.
RDNA3_INT4_BF16_BLOCK_M = 64
# Smallest batch the kernel takes; smaller ones use the Triton kernels. Chosen
# from a per-layer sweep on gfx1151 (Qwen3.6-35B-A3B fp16 and
# Qwen3.8-Flash-Next bf16 MoE shapes), where the kernel was faster than the
# best Triton config from 16 tokens.
RDNA3_INT4_BF16_MIN_TOKENS = 16


@functools.cache
def rdna3_int4_bf16_moe_kernel_available() -> bool:
    """Whether the int4 MoE WMMA GEMM is built and the GPU is gfx1151."""
    if not current_platform.is_rocm():
        return False

    from vllm.platforms.rocm import on_gfx1151

    return (
        on_gfx1151()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "moe_w4a16_prefill_rdna3")
    )


class Rdna3Int4Bf16Experts(TritonWNA16Experts):
    """Triton WNA16 experts with an int4 WMMA GEMM on gfx1151."""

    @staticmethod
    def _supports_current_device() -> bool:
        return rdna3_int4_bf16_moe_kernel_available()

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        # Narrower than the Triton parent, which also runs int8 weights.
        return activation_key is None and weight_key in (
            kInt4Static,
            kInt4StaticAsym,
            kInt4Static32,
            kInt4Static32Asym,
        )

    # Why the kernel cannot run this layer ("" when it can); None until the
    # layer's first forward.
    _wmma_fallback_reason: str | None = None

    def _layer_fallback_reason(
        self, hidden_states: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
    ) -> str:
        """Why `moe_w4a16_prefill_rdna3` cannot run the layer's tensors, or "".

        Covers what the oracle cannot see when it selects the backend: the
        scales are created in the parameter dtype, and the loader fits the
        group size to the layer sizes after selection.
        """
        for w, scale in ((w1, self.w1_scale), (w2, self.w2_scale)):
            if scale is None:
                return "it has no weight scales"
            # The kernel reads x and the scales in one dtype.
            if scale.dtype != hidden_states.dtype:
                return (
                    f"its weight scales are {scale.dtype} and its activations "
                    f"{hidden_states.dtype}"
                )
            # w is [E, N, K / 2], two codes per byte; scale is [E, N, K / group].
            if scale.dim() != 3 or scale.shape[:2] != w.shape[:2]:
                return "its weight scales are not [E, N, K / group]"
            n, k, groups = w.size(1), 2 * w.size(2), scale.size(-1)
            group_size = k // groups if groups and k % groups == 0 else 0
            if group_size < 32 or group_size & (group_size - 1):
                return (
                    f"its weight scales have {groups} groups for {k} input "
                    "channels, and the group size must be a power of two of at "
                    "least 32"
                )
            if n % 64:
                return f"its GEMM output size {n} is not a multiple of 64"
        return ""

    def _use_wmma_kernel(
        self, hidden_states: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
    ) -> bool:
        """Whether this call runs the WMMA kernel. The layer is decided once,
        on its first forward; the batch conditions on every call."""
        if self._wmma_fallback_reason is None:
            self._wmma_fallback_reason = self._layer_fallback_reason(
                hidden_states, w1, w2
            )
            if self._wmma_fallback_reason:
                logger.warning_once(
                    "The rdna3_int4_bf16 MoE backend is selected, but its WMMA "
                    "kernel cannot run a layer: %s. The layer runs the Triton "
                    "WNA16 kernels for every batch size.",
                    self._wmma_fallback_reason,
                )
        if self._wmma_fallback_reason:
            return False
        num_tokens = hidden_states.size(0)
        if num_tokens < RDNA3_INT4_BF16_MIN_TOKENS:
            return False
        return self._lora_context is None and not self._uses_post_gemm2_hook(num_tokens)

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
        if not self._use_wmma_kernel(hidden_states, w1, w2):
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
            topk_ids, RDNA3_INT4_BF16_BLOCK_M, num_align_experts, expert_map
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
            # The kernel reads contiguous float32 routing weights, which is
            # what the routers return, so this does not copy.
            topk_weights.to(torch.float32).contiguous(),
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            rows,
            1,
            not apply_router_weight_on_input,
        )
        self.moe_sum(down_out, output)

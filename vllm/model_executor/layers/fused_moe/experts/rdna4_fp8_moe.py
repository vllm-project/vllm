# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""128x128 block-scaled FP8 MoE decode experts for RDNA4 (gfx1200, gfx1201).

For small batches, `moe_fp8_block_decode_rdna4` replaces the two Triton block
FP8 GEMMs, the SiLU-and-mul re-quantization and the top-k reduction with two
HIP launches. The activations are the ones the modular kernel already
quantized per 128 values (`kFp8Dynamic128Sym`), and the SiLU-and-mul output is
re-quantized per 128 values as `silu_and_mul_per_block_quant` does, so the
kernel computes what the Triton path computes up to summation order.

The weights stay in the `TritonExperts` block-FP8 format, so larger batches and
unsupported configurations fall back to the Triton kernels on the same
tensors. A request therefore decodes with the HIP kernel while the batch has at
most `RDNA4_FP8_DECODE_MAX_TOKENS` tokens.
"""

from math import prod

import torch

import vllm._custom_ops as ops
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
)
from vllm.platforms import current_platform

# Whole-MoE-layer timing on gfx1201 (graph replay, cold weights, Triton with
# its tuned configs where they exist): the decode kernel takes 0.71-0.89x of the
# Triton time at 1-4 tokens on the Qwen4 and Qwen3-30B-A3B shapes, 0.88-0.96x at
# 8 tokens (1.02x for intermediate size 768) and 1.05-1.36x at 16 tokens (more
# above), so larger steps use the Triton kernels.
RDNA4_FP8_DECODE_MAX_TOKENS = 8

_BLOCK = 128
_MAX_TOP_K = 16
# Mirrors dispatch_chunks in csrc/rocm/moe_fp8_block_decode_rdna4.cu.
_CHUNKS_PER_LANE_GROUP = {32: (1, 2, 3, 4, 6, 8), 16: (1, 3, 5), 8: (1, 3, 5)}


def _chunk_layout_supported(dim: int) -> bool:
    """Whether a row of `dim` fp8 values has a lane layout instantiated in the
    kernel (16-byte chunks, 32, 16 or 8 lanes per row)."""
    if dim % _BLOCK != 0:
        return False
    chunks = dim // 16
    for lanes in (32, 16, 8):
        if chunks % lanes == 0:
            return chunks // lanes in _CHUNKS_PER_LANE_GROUP[lanes]
    return False


def moe_fp8_block_decode_workspace_bytes(M: int, top_k: int, inter: int) -> int:
    """Scratch bytes the decode kernel needs: fp32 SiLU-and-mul output for
    every (token, slot) pair (inter = intermediate size)."""
    return M * top_k * inter * 4


def rdna4_fp8_moe_kernel_available() -> bool:
    """Whether the FP8 MoE decode kernel is built and the GPU is gfx1200/1201."""
    if not current_platform.is_rocm():
        return False

    from vllm.platforms.rocm import on_rdna4

    return (
        on_rdna4()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "moe_fp8_block_decode_rdna4")
    )


class Rdna4Fp8BlockDecodeExperts(TritonExperts):
    """Triton block-FP8 experts with a HIP decode path on RDNA4."""

    @staticmethod
    def _supports_current_device() -> bool:
        return rdna4_fp8_moe_kernel_available()

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (
            weight_key == kFp8Static128BlockSym and activation_key == kFp8Dynamic128Sym
        )

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_shape(hidden_dim: int) -> bool:
        return _chunk_layout_supported(hidden_dim)

    def _use_decode_kernel(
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
        workspace2: torch.Tensor,
        apply_router_weight_on_input: bool,
    ) -> bool:
        M, K = hidden_states.shape
        if not 1 <= M <= RDNA4_FP8_DECODE_MAX_TOKENS:
            return False
        if activation != MoEActivation.SILU:
            return False
        if self.activation_config.clamp_limit is not None:
            return False
        if apply_router_weight_on_input or self._lora_context is not None:
            return False
        # The kernel weights and reduces the top-k rows itself.
        if self.defer_finalize or self._uses_post_gemm2_hook(M):
            return False
        if self.w1_bias is not None or self.w2_bias is not None:
            return False
        if self.quantization_emulation or self.block_shape != [_BLOCK, _BLOCK]:
            return False
        w1_scale, w2_scale = self.w1_scale, self.w2_scale
        if w1_scale is None or w2_scale is None or a1q_scale is None:
            return False

        fp8 = torch.float8_e4m3fn
        if not (hidden_states.dtype == w1.dtype == w2.dtype == fp8):
            return False
        if output.dtype not in (torch.bfloat16, torch.float16):
            return False
        if not (
            w1_scale.dtype == w2_scale.dtype == a1q_scale.dtype == torch.float32
            and topk_weights.dtype == torch.float32
            and topk_ids.dtype in (torch.int32, torch.int64)
        ):
            return False
        if topk_ids.size(1) > _MAX_TOP_K:
            return False
        if expert_map is not None and (
            expert_map.dtype != torch.int32 or expert_map.numel() != global_num_experts
        ):
            return False

        E, inter = w2.size(0), w2.size(2)
        if K % _BLOCK != 0 or inter % _BLOCK != 0:
            return False
        if not (_chunk_layout_supported(K) and _chunk_layout_supported(inter)):
            return False
        if w1.shape != (E, 2 * inter, K) or w2.shape != (E, K, inter):
            return False
        if w1_scale.shape != (E, 2 * inter // _BLOCK, K // _BLOCK):
            return False
        if w2_scale.shape != (E, K // _BLOCK, inter // _BLOCK):
            return False
        if a1q_scale.shape != (M, K // _BLOCK):
            return False
        for t in (hidden_states, a1q_scale, output, w1, w2, w1_scale, w2_scale):
            if not t.is_contiguous():
                return False
        if any(t.data_ptr() % 16 for t in (hidden_states, w1, w2, workspace2)):
            return False
        scratch = moe_fp8_block_decode_workspace_bytes(M, topk_ids.size(1), inter)
        return workspace2.numel() * workspace2.element_size() >= scratch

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
        workspace13, workspace2, output = super().workspace_shapes(
            M,
            N,
            K,
            topk,
            global_num_experts,
            local_num_experts,
            expert_tokens_meta,
            activation,
        )
        if M <= RDNA4_FP8_DECODE_MAX_TOKENS:
            # The decode kernel's h lives in workspace2 (N is the gate_up
            # width, 2x the intermediate size).
            itemsize = self.workspace_dtype(self.moe_config.in_dtype).itemsize
            needed = -(
                -moe_fp8_block_decode_workspace_bytes(M, topk, N // 2) // itemsize
            )
            if needed > prod(workspace2):
                workspace2 = (needed,)
        return workspace13, workspace2, output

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
        if not self._use_decode_kernel(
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
            workspace2,
            apply_router_weight_on_input,
        ):
            return super().apply(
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

        assert self.w1_scale is not None and self.w2_scale is not None
        assert a1q_scale is not None
        # The kernel maps global ids through expert_map itself and skips slots
        # whose local expert is outside [0, E), which is where expert_map
        # sends experts owned by other ranks (-1).
        ops.moe_fp8_block_decode_rdna4(
            output,
            hidden_states,
            a1q_scale,
            topk_ids.contiguous(),
            topk_weights.contiguous(),
            expert_map,
            workspace2.view(-1),
            w1,
            self.w1_scale,
            w2,
            self.w2_scale,
        )
        return None

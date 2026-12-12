# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 FlashMLA with head-major FP8 output on Hopper."""

import torch

from vllm.config import VllmConfig
from vllm.config.cache import CacheDType
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    dequant_mxfp8_to_bf16,
)
from vllm.model_executor.utils import refill_derived
from vllm.models.deepseek_v41.nvidia.flash_mla_mega_attn import (
    DeepseekV4MegaAttnAttention,
    alloc_mega_attn_output,
)
from vllm.platforms import current_platform
from vllm.v1.attention.ops.flashmla import is_flashmla_sparse_supported


def sm90_mega_attn_unavailable_reason() -> str | None:
    if not current_platform.is_device_capability(90):
        return "Head-major FlashMLA MegaAttention requires SM90."
    available, reason = is_flashmla_sparse_supported()
    if not available:
        return reason or "FlashMLA sparse attention is unavailable."
    # Older FlashMLA builds export both names with an SM100-only schema.
    for op_name in (
        "fused_norm_rope_attn_rope_cast_fwd",
        "fused_norm_rope_attn_rope_cast_decode",
    ):
        op = getattr(torch.ops._flashmla_C, op_name, None)
        if op is None or not any(
            a.name == "head_major" for a in op.default._schema.arguments
        ):
            return "Rebuild vLLM with FlashMLA's SM90 head-major attention kernels."
    if not hasattr(torch.ops._C, "dsv41_cutlass_wo_a"):
        return "Rebuild vLLM with the SM90 CUTLASS wo_a kernel."
    return None


class DeepseekV41SM90MegaAttention(DeepseekV4MegaAttnAttention):
    """Head-major Q and K128 block scales for the grouped CUTLASS projection."""

    _sf_args = (128, True, True, False)
    _layout_args = (True,)

    def __init__(self, vllm_config: VllmConfig, *args, **kwargs) -> None:
        if vllm_config.cache_config.cache_dtype not in ("auto", "fp8", "fp8_ds_mla"):
            raise ValueError("SM90 MegaAttention requires the FP8 DS-MLA cache.")
        config = vllm_config.model_config.hf_text_config
        if vllm_config.parallel_config.tensor_parallel_size != 1 or (
            config.num_attention_heads,
            config.o_groups,
            config.head_dim,
            config.qk_rope_head_dim,
            config.o_lora_rank,
        ) != (64, 8, 512, 64, 1024):
            raise ValueError(
                "SM90 FlashMLA MegaAttention requires TP1, H64, D512, "
                "64 RoPE channels and eight 1024-channel wo_a groups."
            )
        if error := sm90_mega_attn_unavailable_reason():
            raise ValueError(error)
        super().__init__(vllm_config, *args, **kwargs)

    @property
    def packed_kv_cache_dtype(self) -> CacheDType:
        return "fp8_ds_mla"

    def _init_projection_layout(self) -> None:
        # Both projections use checkpoint head order. CUTLASS weights are
        # prepared after the checkpoint's own scale factors have been applied.
        self.wo_a_fp8: torch.Tensor | None = None
        self.wo_a_scale: torch.Tensor | None = None

    @torch.no_grad()
    def process_weights_after_loading(self) -> None:
        weight = self.wo_a.weight.detach()
        if weight.shape not in ((8192, 4096), (8, 1024, 4096)):
            raise ValueError(f"Expected head-major wo_a weights, got {weight.shape}.")
        if weight.dtype == torch.float8_e4m3fn:
            # MXFP8 emulation with load-time dequantization disabled.
            scales = self.wo_a.weight_scale
            if scales.dtype not in (torch.uint8, torch.float8_e8m0fnu) or (
                scales.shape != (*weight.shape[:-1], 128)
            ):
                raise ValueError("Expected one MXFP8 E8M0 scale per 32 wo_a weights.")
            weight = dequant_mxfp8_to_bf16(weight, scales.view(torch.uint8))
        elif weight.dtype != torch.bfloat16:
            raise ValueError(
                f"Expected BF16 or MXFP8 wo_a weights, got {weight.dtype}."
            )
        blocks = weight.reshape(8, 8, 128, 32, 128).float()
        amax = blocks.abs().amax((2, 4)).clamp_min_(1e-30)
        scale = (amax / torch.finfo(torch.float8_e4m3fn).max).log2().ceil().exp2()
        packed = (blocks / scale[:, :, None, :, None]).to(torch.float8_e4m3fn)
        refill_derived(self, "wo_a_fp8", packed.view(8, 1024, 4096))
        refill_derived(self, "wo_a_scale", scale)

    def _alloc_attn_out(
        self, num_tokens: int, hidden_states: torch.Tensor
    ) -> QuantizedActivation:
        return alloc_mega_attn_output(
            num_tokens, self.n_wv_group, hidden_states.device, head_major=True
        )

    def _o_proj(
        self, attn_out: QuantizedActivation, positions: torch.Tensor
    ) -> torch.Tensor:
        assert self.wo_a_fp8 is not None and self.wo_a_scale is not None
        out = attn_out.data.new_empty(
            (attn_out.data.shape[0], self.n_local_groups, self.o_lora_rank),
            dtype=torch.bfloat16,
        )
        torch.ops._C.dsv41_cutlass_wo_a(
            out, attn_out.data, attn_out.scale, self.wo_a_fp8, self.wo_a_scale
        )
        return self._wo_b_proj(out.flatten(1))

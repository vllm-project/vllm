# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 MLA decode of up to 16 rows on AITER's gfx942 kernels, None if not covered"""

import functools
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.forward_context import in_piecewise_cudagraph
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from .mla import KimiK3MultiHeadLatentAttentionWrapper


@functools.cache
def _aiter() -> SimpleNamespace | None:
    if not rocm_aiter_ops.is_mla_enabled():
        return None
    try:
        from aiter.ops.asm.mla_decode_96h import (
            mla_decode_96h_ends_support,
            mla_decode_96h_query,
            mla_decode_96h_value_gate,
        )
    except ImportError:
        return None
    return SimpleNamespace(
        supports=mla_decode_96h_ends_support,
        query=mla_decode_96h_query,
        value_gate=mla_decode_96h_value_gate,
    )


def try_forward(
    module: "KimiK3MultiHeadLatentAttentionWrapper",
    hidden_states: torch.Tensor | QuantizedActivation,
    num_tokens: int,
) -> torch.Tensor | None:
    if (
        not envs.VLLM_ROCM_USE_AITER_GFX942_DECODE
        or not module._fold_qb_uk
        or module._w_fold is None
        or not (module._qkv_gate_fused or module.g_proj is not None)
        or torch.compiler.is_compiling()
        or (aiter := _aiter()) is None
        or not aiter.supports(
            num_tokens,
            module.num_heads,
            module.kv_lora_rank,
            module.q_lora_rank,
            module.v_head_dim,
        )
        or in_piecewise_cudagraph()
    ):
        return None
    attn = module.mla_attn
    metadata, layer, kv_cache, slots = get_attention_context(attn.layer_name)
    if (
        metadata is None
        or slots is None
        or kv_cache.numel() == 0
        or metadata.num_actual_tokens != metadata.num_decode_tokens
        or not module._w_fold.dtype == attn.kv_b_proj.weight.dtype == torch.bfloat16
        or attn.is_aiter_triton_fp4_bmm_enabled
        or attn.is_aiter_triton_fp8_bmm_enabled
        or hasattr(attn.kv_b_proj, "apply_mla_absorbed_kv_b_lora")
        or attn.impl.decode_96h(metadata) is None
    ):
        return None

    qkv = module.fused_qkv_a_proj(hidden_states)[0]
    widths = [module.q_lora_rank, module.kv_lora_rank, module.qk_rope_head_dim]
    q_c, kv_c, k_pe, gate = qkv.split([*widths, qkv.shape[-1] - sum(widths)], dim=-1)
    q_norm, kv_norm = module.q_a_layernorm, module.kv_a_layernorm
    fp8_dtype = current_platform.fp8_dtype()
    if kv_cache.dtype != fp8_dtype:
        kv_cache = kv_cache.view(fp8_dtype)
    query = aiter.query(
        q_c,
        kv_c,
        k_pe,
        module._w_fold,
        q_norm.weight,
        kv_norm.weight,
        q_norm.variance_epsilon,
        kv_norm.variance_epsilon,
        kv_cache.view(-1, kv_cache.shape[-1]),
        slots.flatten(),
        layer._q_scale,
        layer._k_scale,
    )
    out, _ = attn.impl.forward_mqa(
        query[:, : module.num_heads], kv_cache, metadata, attn
    )
    if module.g_proj is not None:
        gate = module.g_proj(hidden_states)[0]
    return aiter.value_gate(out, attn.kv_b_proj.weight, gate)

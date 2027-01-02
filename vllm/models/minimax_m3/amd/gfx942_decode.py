# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Captured decode of the dense MiniMax M3 attention on AITER's gfx942 kernels."""

import functools
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

from vllm import _custom_ops as ops
from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import CompilationMode, CUDAGraphMode, get_current_vllm_config
from vllm.distributed.kv_transfer import has_kv_transfer_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.platforms import current_platform
from vllm.v1.attention.backends.rocm_attn import PagedAttention, RocmAttentionImpl

if TYPE_CHECKING:
    from .model import MiniMaxM3Attention

logger = init_logger(__name__)

_HEADS = (64, 4)
_KV_CACHE_DTYPES = ("fp8", "fp8_e4m3")
_TIMED = {
    (1, 16): 131073,
    (49, 63): 16385,
    (64, 64): 131073,
    (193, 256): 4097,
}
_SHORTEST = 1024


def _is_mi300x() -> bool:
    try:
        return current_platform.get_device_name() == "AMD_Instinct_MI300X"
    except Exception as e:
        logger.debug("Failed to get the device name: %s", e)
        return False


@functools.cache
def _aiter() -> SimpleNamespace | None:
    if not (rocm_aiter_ops.is_enabled() and _is_mi300x()):
        return None
    try:
        from aiter.ops.asm.gemm_a16w16_decode import (
            gemm_a16w16_decode_pack,
            gemm_a16w16_decode_pack_load,
            gemm_a16w16_decode_packed,
            gemm_a16w16_decode_packed_supports,
            gemm_a16w16_decode_wide,
            gemm_a16w16_decode_wide_supports,
        )
        from aiter.ops.asm.paged_attn_decode import (
            paged_attn_decode,
            paged_attn_decode_long,
            paged_attn_decode_long_supports,
            paged_attn_decode_supports,
        )
    except ImportError:
        return None
    return SimpleNamespace(
        pack=gemm_a16w16_decode_pack,
        pack_load=gemm_a16w16_decode_pack_load,
        packed=gemm_a16w16_decode_packed,
        packed_supports=gemm_a16w16_decode_packed_supports,
        wide=gemm_a16w16_decode_wide,
        wide_supports=gemm_a16w16_decode_wide_supports,
        decode=paged_attn_decode,
        decode_supports=paged_attn_decode_supports,
        decode_long=paged_attn_decode_long,
        decode_long_supports=paged_attn_decode_long_supports,
    )


def pack_weight(weight: torch.Tensor, copy: bool = True) -> torch.Tensor | None:
    aiter = _aiter()
    if aiter is None:
        return None
    if not copy:
        aiter.pack_load(weight)
        return None
    return aiter.pack(weight)


def prepare_projections(module: "MiniMaxM3Attention") -> None:
    config, impl = get_current_vllm_config(), module.attn.impl
    compilation = config.compilation_config
    if (
        not envs.VLLM_ROCM_USE_AITER_GFX942_DECODE
        or compilation.mode != CompilationMode.NONE
        or (module.num_heads, module.num_kv_heads) != _HEADS
        or type(impl) is not RocmAttentionImpl
        or impl.kv_cache_dtype not in _KV_CACHE_DTYPES
    ):
        return
    model = config.model_config
    timed = model is None or model.max_model_len <= max(_TIMED.values())
    for layer in (module.qkv_proj, module.o_proj):
        layer.pack_weight = pack_weight
        layer.pack_at_load = timed and compilation.cudagraph_mode.has_full_cudagraphs()


def _linear(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    aiter, weight = _aiter(), layer.weight
    if layer.weight_packed is None:
        layer.weight_packed = pack_weight(weight)
    packed = layer.weight_packed
    if packed is not None:
        if aiter.wide_supports(x, weight, packed):
            return aiter.wide(x, weight, packed)
        if aiter.packed_supports(x, weight, packed):
            return aiter.packed(x, weight, packed)
    return torch.nn.functional.linear(x, weight)


def _is_plain_linear(layer: torch.nn.Module) -> bool:
    return (
        hasattr(layer, "weight_packed")
        and layer.weight.dtype == torch.bfloat16
        and layer.bias is None
    )


def _is_timed(tokens: int, max_seq_len: int) -> bool:
    return any(
        first <= tokens <= last and _SHORTEST <= max_seq_len <= longest
        for (first, last), longest in _TIMED.items()
    )


def try_forward(
    module: "MiniMaxM3Attention", positions: torch.Tensor, x: torch.Tensor
) -> torch.Tensor | None:
    if not (
        envs.VLLM_ROCM_USE_AITER_GFX942_DECODE
        and torch.cuda.is_current_stream_capturing()
        and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
        and not has_kv_transfer_group()
    ):
        return None
    aiter, attn = _aiter(), module.attn
    impl = attn.impl
    metadata, _, kv_cache, slots = get_attention_context(attn.layer_name)
    if (
        aiter is None
        or type(x) is not torch.Tensor
        or x.dim() != 2
        or x.dtype != torch.bfloat16
        or not all(map(_is_plain_linear, (module.qkv_proj, module.o_proj)))
        or metadata is None
        or metadata.max_query_len != 1
        or slots is None
        or not (x.shape[0] == metadata.num_actual_tokens == metadata.seq_lens.shape[0])
        or not _is_timed(x.shape[0], metadata.max_seq_len)
        or type(impl) is not RocmAttentionImpl
        or impl.kv_cache_dtype not in _KV_CACHE_DTYPES
        or impl.alibi_slopes is not None
        or impl.sinks is not None
        or impl.sliding_window[0] != -1
        or impl._use_interleaved_v_cache
        or attn.query_quant is not None
        or attn.kv_sharing_target_layer_name is not None
    ):
        return None

    tokens, max_seq_len = x.shape[0], metadata.max_seq_len
    heads, kv_heads = module.num_heads, module.num_kv_heads
    keys, values = PagedAttention.split_kv_cache(
        kv_cache.transpose(0, 1), kv_heads, module.head_dim
    )
    scales = (attn._k_scale, attn._v_scale)
    lens = (metadata.block_table, metadata.seq_lens, max_seq_len)
    like_qkv = x.new_empty(tokens, heads + 2 * kv_heads, module.head_dim)
    like_query = like_qkv[:, :heads]
    operands = (keys, values, *lens)
    if aiter.decode_long_supports(like_query, *operands, *scales):
        decode = aiter.decode_long
    elif max_seq_len <= 128 * 1024 and aiter.decode_supports(
        like_query, *operands, *scales
    ):
        decode = aiter.decode
    else:
        return None
    del like_qkv, like_query

    qkv = _linear(module.qkv_proj, x)
    ops.fused_minimax_m3_qknorm_rope_kv_insert(
        qkv,
        module.q_norm.weight,
        module.k_norm.weight,
        module.rotary_emb.cos_sin_cache,
        positions,
        heads,
        kv_heads,
        module.rotary_emb.rotary_dim,
        module.q_norm.variance_epsilon,
        kv_cache_dtype="auto",
    )
    query, key, value = qkv.view(tokens, -1, module.head_dim).split(
        [heads, kv_heads, kv_heads], dim=1
    )
    impl.do_kv_cache_update(attn, key, value, kv_cache, slots)

    out = torch.empty_like(query, memory_format=torch.contiguous_format)
    decode(query, *operands, impl.scale, *scales, out)
    return _linear(module.o_proj, out.view(tokens, -1))

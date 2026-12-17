# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV-cache views and the scheduled (verify, prefill) attention calls shared
by the ZAYA attention paths."""

from typing import TYPE_CHECKING

import torch

from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import (
    get_attention_context,
    unified_attention_with_output,
    unified_kv_cache_update,
)
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import is_quantized_kv_cache

if TYPE_CHECKING:
    from .attention import ZayaAttention


def _quantize_query(attn: Attention, query: torch.Tensor) -> torch.Tensor:
    """Queries for a quantized KV cache, as `Attention.forward` makes them."""
    if attn.query_quant is not None and attn.impl.supports_quant_query_input:
        shape = query.shape
        # The quant kernel reads rows densely; q is a strided view of q/k/v
        flat = query.reshape(shape[0], -1).contiguous()
        query = attn.query_quant(flat, attn._q_scale)[0].view(shape)
    return query


def _paged_cache(attention: "ZayaAttention"):
    """The layer's metadata, layer, key and value caches, and optional descales."""
    metadata, layer, kv_cache, _ = get_attention_context(attention.attn.layer_name)
    # The request count only sizes descales (AR layers have no canvas)
    canvas = attention.canvas
    num_reqs = canvas.num_reqs if canvas is not None else 0
    key_cache, value_cache, descales = _cache_views(
        attention, layer, kv_cache, num_reqs
    )
    return metadata, layer, key_cache, value_cache, descales


def _cache_views(attention: "ZayaAttention", layer, kv_cache, num_reqs: int):
    """Key and value cache views of `kv_cache`, plus descales for `num_reqs`
    requests when the cache is quantized."""
    impl = layer.impl
    key_cache, value_cache = kv_cache.transpose(1, 2).split(layer.head_size, dim=-1)
    descales = {}
    if is_quantized_kv_cache(layer.kv_cache_dtype):
        fp8 = current_platform.fp8_dtype()
        key_cache, value_cache = key_cache.view(fp8), value_cache.view(fp8)
        shape = (num_reqs, attention.num_kv_heads)
        descales = dict(
            q_descale=impl._descale(layer._q_scale, layer._q_scale_float, shape),
            k_descale=impl._descale(layer._k_scale, layer._k_scale_float, shape),
            v_descale=impl._descale(layer._v_scale, layer._v_scale_float, shape),
        )
    return key_cache, value_cache, descales


def _scheduled_attention(
    attention: "ZayaAttention",
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """The usual attention of the scheduled rows, written into `output`."""
    attn = attention.attn
    query = _quantize_query(attn, query)
    query, key, value, output = (
        x.unflatten(1, (-1, attention.head_dim)) for x in (query, key, value, output)
    )
    dep = None
    if not attn.attn_backend.forward_includes_kv_cache_update:
        dep = unified_kv_cache_update(key, value, attn.layer_name)
    unified_attention_with_output(
        query, key, value, output, attn.layer_name, kv_cache_dummy_dep=dep
    )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm glue for the `nvidia/` drafting attention call sites (gated on
`current_platform.is_rocm()`): cache layout, the canvas context and the joint
verify+canvas pass in Triton (`canvas_triton`, `joint_triton`), or on
gfx950 in one HIP kernel (`sf_attention`); TF's verify and draft forwards on
gfx950 in `tf_attention`."""

from typing import TYPE_CHECKING

import torch

from vllm.platforms.rocm import on_gfx950

from . import sf_attention, tf_attention

if TYPE_CHECKING:
    from ..nvidia.attention import ZayaAttention

# The joint pass keeps a request's verify rows in one query tile
_JOINT_MAX_VERIFY_ROWS = 16
# TF decode takes `tf_attention` from this many requests; the default path is
# faster below it
_TF_MIN_REQS = 8
# AR decode takes split-K tf_attention above this many requests, where it is
# faster than ROCM_AITER_UNIFIED_ATTN; it is slower below
_AR_SPLITK_MIN_REQS = 64


def split_kv_cache(kv_cache: torch.Tensor, head_size: int):
    """`[blocks, block, kv_heads, head]` key and value views of a layer's cache.
    ROCM_AITER_UNIFIED_ATTN stores `[blocks, 2, block, kv_heads, head]`; the
    other backends `[blocks, kv_heads, block, 2 * head]` after the transpose."""
    if kv_cache.dim() == 5 and kv_cache.shape[1] == 2:
        return kv_cache[:, 0], kv_cache[:, 1]
    return kv_cache.transpose(1, 2).split(head_size, dim=-1)


def check_canvas(attention: "ZayaAttention", descales: dict) -> None:
    """What the ROCm canvas kernels support: a BF16 KV cache and full attention."""
    assert not descales, (
        "single_forward and double_forward on ROCm need a BF16 KV cache (no FP8 KV)"
    )
    assert not getattr(attention.attn, "sliding_window", None), (
        "single_forward and double_forward on ROCm do not support sliding-window layers"
    )


def _tf_step(
    block_table: torch.Tensor,
    key_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor | None,
):
    """`tf_attention`'s page table and, from `seq_lens` (cached tokens plus the
    scheduled rows), the prefix lengths; computed once per forward and shared
    by every layer."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    context = get_forward_context() if is_forward_context_available() else None
    key = (
        block_table.data_ptr(),
        tuple(block_table.shape),
        key_cache.shape[1],
        key_cache.stride(0),
        key_cache.stride(1),
        query_start_loc.data_ptr(),
        None if seq_lens is None else seq_lens.data_ptr(),
    )
    cached = None if context is None else context.additional_kwargs.get("zaya_tf_step")
    if cached is not None and cached[0] == key:
        return cached[1]
    pages = tf_attention.page_table(block_table, key_cache)
    prefix = None
    if seq_lens is not None:
        rows = query_start_loc[1:] - query_start_loc[:-1]
        prefix = (seq_lens[: rows.shape[0]] - rows).to(torch.int32)
    result = (pages, prefix)
    if context is not None:
        context.additional_kwargs["zaya_tf_step"] = (key, result)
    return result


def tf_verify_attention(
    attention: "ZayaAttention",
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
) -> bool:
    """The scheduled rows of a drafting forward without a canvas (TF verify) on
    gfx950 in `tf_attention`, from _TF_MIN_REQS requests with at most 32 rows
    each; stores their keys and values first. Returns False otherwise."""
    from vllm.model_executor.layers.attention.attention import (
        get_attention_context,
        unified_kv_cache_update,
    )

    from ..nvidia.attention_ops import _cache_views

    attn = attention.attn
    metadata, layer, kv_cache, _ = get_attention_context(attn.layer_name)
    if (
        metadata is None
        or not hasattr(metadata, "seq_lens")
        or metadata.seq_lens.shape[0] < _TF_MIN_REQS
        or getattr(metadata, "causal", True) is not True
        or not 1 < metadata.max_query_len <= tf_attention.MAX_ROWS
        or getattr(attn, "sliding_window", None)
    ):
        return False
    head_dim = attention.head_dim
    query, key, value, output = (
        x.unflatten(1, (-1, head_dim)) for x in (query, key, value, output)
    )
    key_cache, value_cache, descales = _cache_views(
        attention, layer, kv_cache, metadata.seq_lens.shape[0]
    )
    if descales or not tf_attention.supports(metadata.max_query_len, query, key_cache):
        return False
    if not (
        attention.qkv_proj._kv_stored
        or attn.attn_backend.forward_includes_kv_cache_update
    ):
        unified_kv_cache_update(key, value, attn.layer_name)
    pages, prefix = _tf_step(
        metadata.block_table, key_cache, metadata.query_start_loc, metadata.seq_lens
    )
    tf_attention.tf_attention(
        query,
        key,
        value,
        key_cache,
        value_cache,
        pages,
        metadata.query_start_loc,
        prefix,
        layer.impl.scale,
        output,
        metadata.max_query_len,
        seed_root=False,
    )
    return True


def tf_draft_attention(
    attention: "ZayaAttention",
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
) -> bool:
    """A TF draft forward's rows (`double_forward_draft`: the newest token, then the
    canvas) on gfx950 in `tf_attention`: against the cache through the newest
    token's position, then to each other with the newest token causal. Returns
    False where the kernel does not apply."""
    from ..nvidia.attention_ops import _paged_cache

    canvas = attention.canvas
    assert canvas is not None
    if (
        not canvas.leading_token
        or canvas.num_reqs < _TF_MIN_REQS
        or canvas.segment_rows > tf_attention.MAX_ROWS
    ):
        return False
    _, layer, key_cache, value_cache, descales = _paged_cache(attention)
    check_canvas(attention, descales)
    if not tf_attention.supports(canvas.segment_rows, query, key_cache):
        return False
    pages, _ = _tf_step(canvas.block_table, key_cache, canvas.query_start_loc, None)
    tf_attention.tf_attention(
        query,
        key,
        value,
        key_cache,
        value_cache,
        pages,
        canvas.query_start_loc,
        canvas.context_lens,
        layer.impl.scale,
        output,
        canvas.segment_rows,
        seed_root=True,
    )
    return True


def canvas_context(attention: "ZayaAttention", query: torch.Tensor):
    """The canvas rows' attention to their request's cache through the anchor
    (non-causal) and its natural-log LSE, as `flash_attn_varlen_func` returns."""
    from ..nvidia.attention_ops import _paged_cache, _quantize_query
    from .canvas_triton import canvas_context_triton

    canvas = attention.canvas
    assert canvas is not None
    _, layer, key_cache, value_cache, descales = _paged_cache(attention)
    check_canvas(attention, descales)
    return canvas_context_triton(
        _quantize_query(layer, query),
        key_cache,
        value_cache,
        canvas.context_lens,
        canvas.block_table,
        layer.impl.scale,
        canvas.segment_rows,
    )


def joint_attention(
    attention: "ZayaAttention",
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
) -> bool:
    """Decode requests' verify rows and canvas context in one Triton pass over
    the paged KV, so each step reads the cache once. Uniform decode batches only
    (every request has the same number of scheduled rows); returns False
    otherwise, for the two-pass path."""
    from vllm.model_executor.layers.attention.attention import (
        get_attention_context,
        unified_kv_cache_update,
    )

    from ..nvidia.attention_ops import _paged_cache, _quantize_query
    from ..nvidia.single_forward_attention import _merge_canvas_self_attention
    from .joint_triton import joint_attention_triton

    canvas = attention.canvas
    assert canvas is not None
    n, num_reqs = canvas.num_tokens, canvas.num_reqs
    if (
        not n
        or not num_reqs
        or n % num_reqs
        or n // num_reqs > _JOINT_MAX_VERIFY_ROWS
        or canvas.segment_rows != canvas.rows
    ):
        return False
    metadata, layer, key_cache, value_cache, descales = _paged_cache(attention)
    if metadata is None or getattr(metadata, "max_query_len", None) != n // num_reqs:
        return False
    check_canvas(attention, descales)
    head_dim = attention.head_dim
    query, key, value, output = (
        x.unflatten(1, (-1, head_dim)) for x in (query, key, value, output)
    )
    if not attention.qkv_proj._kv_stored and (
        get_attention_context(attention.attn.layer_name)[3] is None
        or not attention.attn.attn_backend.forward_includes_kv_cache_update
    ):
        unified_kv_cache_update(key[:n], value[:n], attention.attn.layer_name)
    anchors = canvas.anchor_positions
    assert anchors is not None
    queries = _quantize_query(layer, query)
    block_table = metadata.block_table[:num_reqs]
    if on_gfx950() and sf_attention.supports(
        num_reqs, n // num_reqs, canvas.rows, queries, key_cache
    ):
        sf_attention.sf_attention(
            queries,
            key,
            value,
            key_cache,
            value_cache,
            block_table,
            anchors,
            layer.impl.scale,
            output,
            canvas.max_reqs,
        )
        return True
    out_verify, context, context_lse = joint_attention_triton(
        queries[:n],
        queries[n:],
        key_cache,
        value_cache,
        block_table,
        anchors.to(torch.int32),
        layer.impl.scale,
        n // num_reqs,
        canvas.rows,
    )
    output[:n].copy_(out_verify)
    _merge_canvas_self_attention(
        attention,
        query[n:],
        key[n:],
        value[n:],
        context,
        context_lse,
        canvas.query_start_loc,
        output[n:],
    )
    return True


def ar_decode_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    """`zaya_ar_decode_attention`: AR attention whose keys and values the CCA
    kernel already stored. Decode steps (one row per request) of more than
    _AR_SPLITK_MIN_REQS requests run gfx950's split-K `tf_attention`; other
    steps, and FP8 caches, run the backend's attention."""
    from vllm.model_executor.layers.attention.attention import (
        get_attention_context,
        unified_attention_with_output,
    )

    metadata, layer, kv_cache, _ = get_attention_context(layer_name)
    if (
        metadata is not None
        and hasattr(metadata, "seq_lens")
        and getattr(metadata, "max_query_len", 0) == 1
        and getattr(metadata, "causal", True) is True
        and not getattr(layer, "sliding_window", None)
        and query.shape[0] == metadata.seq_lens.shape[0] > _AR_SPLITK_MIN_REQS
        and kv_cache.dtype == query.dtype
    ):
        key_cache, value_cache = split_kv_cache(kv_cache, layer.head_size)
        if tf_attention.supports(1, query, key_cache):
            pages, prefix = _tf_step(
                metadata.block_table,
                key_cache,
                metadata.query_start_loc,
                metadata.seq_lens,
            )
            tf_attention.tf_attention(
                query,
                key,
                value,
                key_cache,
                value_cache,
                pages,
                metadata.query_start_loc,
                prefix,
                layer.impl.scale,
                output,
                1,
                seed_root=False,
            )
            return
    unified_attention_with_output(query, key, value, output, layer_name)

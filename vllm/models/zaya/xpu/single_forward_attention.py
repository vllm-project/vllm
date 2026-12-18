# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XPU canvas attention: paged context and bidirectional self-attention."""

from typing import TYPE_CHECKING

import torch

from vllm._xpu_ops import xpu_ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import get_forward_context
from vllm.triton_utils import tl, triton

from .attention_ops import _paged_cache, _quantize_query, _scheduled_attention
from .canvas import ZayaCanvas

if TYPE_CHECKING:
    from .attention import ZayaAttention


@triton.jit
def _canvas_self_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    context_ptr,
    context_lse_ptr,
    context_start_ptr,
    out_ptr,
    stride_q,
    stride_qh,
    stride_k,
    stride_kh,
    stride_v,
    stride_vh,
    stride_c,
    stride_ch,
    stride_lse,
    stride_lse_row,
    stride_o,
    stride_oh,
    scale,
    ROWS: tl.constexpr,
    ROWS_P: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    CAUSAL_LEAD: tl.constexpr,
):
    """One canvas segment and query head: bidirectional attention within the
    segment (its first row attends only itself if CAUSAL_LEAD), merged by LSE
    with the segment's attention to the cache, whose rows start at
    `context_start[segment]`.
    """
    seg = tl.program_id(0)
    head = tl.program_id(1)
    kv_head = head // GROUP
    d = tl.arange(0, D)
    local = tl.arange(0, ROWS_P)
    valid = local < ROWS
    clamped = tl.minimum(local, ROWS - 1)
    context_start = tl.load(context_start_ptr + seg)
    row = seg * ROWS + clamped
    context_row = context_start + clamped
    q = tl.load(q_ptr + row[:, None] * stride_q + head * stride_qh + d)
    k = tl.load(k_ptr + row[:, None] * stride_k + kv_head * stride_kh + d)
    v = tl.load(v_ptr + row[:, None] * stride_v + kv_head * stride_vh + d)
    context_lse = tl.load(
        context_lse_ptr + head * stride_lse + context_row * stride_lse_row
    )
    context = tl.load(
        context_ptr + context_row[:, None] * stride_c + head * stride_ch + d
    ).to(tl.float32)
    s = tl.dot(q, tl.trans(k)) * scale
    visible = valid[None, :]
    if CAUSAL_LEAD:
        visible = visible & ((local[:, None] > 0) | (local[None, :] == 0))
    s = tl.where(visible, s, float("-inf"))
    m = tl.max(s, 1)
    p = tl.exp(s - m[:, None])
    norm = tl.sum(p, 1)
    own = tl.dot(p.to(v.dtype), v)
    own = own / norm[:, None]
    own_lse = m + tl.log(norm)
    lse = tl.maximum(own_lse, context_lse)
    lse = lse + tl.log(tl.exp(own_lse - lse) + tl.exp(context_lse - lse))
    # A row may have no cached keys of its own
    context = tl.where((context_lse > float("-inf"))[:, None], context, 0.0)
    out = (
        context * tl.exp(context_lse - lse)[:, None]
        + own * tl.exp(own_lse - lse)[:, None]
    )
    tl.store(
        out_ptr + row[:, None] * stride_o + head * stride_oh + d,
        out.to(out_ptr.dtype.element_ty),
        mask=valid[:, None],
    )


def _canvas_attention(
    attention: "ZayaAttention",
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Canvas rows attend to their request's cached tokens through its anchor
    and, bidirectionally, to their own canvas; the two parts merge by LSE."""
    canvas: ZayaCanvas = attention.canvas  # type: ignore[assignment]
    _, layer, key_cache, value_cache, descales = _paged_cache(attention)
    context, context_lse = xpu_ops.flash_attn_varlen_func(
        q=_quantize_query(layer, query),
        k=key_cache,
        v=value_cache,
        cu_seqlens_q=canvas.query_start_loc,
        max_seqlen_q=canvas.segment_rows,
        seqused_k=canvas.context_lens,
        # A bound that stays valid during graph replay.
        max_seqlen_k=canvas.max_model_len,
        softmax_scale=layer.impl.scale,
        causal=False,
        block_table=canvas.block_table,
        return_softmax_lse=True,
        fa_version=layer.impl.vllm_flash_attn_version,
        **descales,
    )
    _merge_canvas_self_attention(
        attention,
        query,
        key,
        value,
        context,
        context_lse,
        canvas.query_start_loc,
        output,
    )


def _merge_canvas_self_attention(
    attention: "ZayaAttention",
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    context: torch.Tensor,
    context_lse: torch.Tensor,
    context_start: torch.Tensor,
    output: torch.Tensor,
) -> None:
    canvas: ZayaCanvas = attention.canvas  # type: ignore[assignment]
    num_heads, num_kv_heads = query.shape[1], key.shape[1]
    grid = (canvas.num_reqs, num_heads)
    _canvas_self_attention_kernel[grid](
        query,
        key,
        value,
        context,
        context_lse,
        context_start,
        output,
        query.stride(0),
        query.stride(1),
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        context.stride(0),
        context.stride(1),
        context_lse.stride(0),
        context_lse.stride(1),
        output.stride(0),
        output.stride(1),
        attention.attn.impl.scale,
        ROWS=canvas.segment_rows,
        ROWS_P=triton.next_power_of_2(canvas.segment_rows),
        GROUP=num_heads // num_kv_heads,
        D=query.shape[2],
        CAUSAL_LEAD=canvas.leading_token,
        num_warps=8 if canvas.num_reqs <= 16 else 2,
    )


@eager_break_during_capture
def _zaya_single_forward_attend(
    proj: torch.Tensor,
    positions: torch.Tensor,
    qkv: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    """Run CCA and drafting attention as one opaque op for piecewise graphs."""
    attention = get_forward_context().no_compile_layers[layer_name]
    attention.qkv_proj.mix(proj, positions, qkv)
    q, k, v = qkv.split([attention.q_size, attention.kv_size, attention.kv_size], -1)
    _single_forward_attention(attention, q, k, v, output)


def _single_forward_attention(
    attention: "ZayaAttention",
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
) -> None:
    canvas: ZayaCanvas = attention.canvas  # type: ignore[assignment]
    n = canvas.num_tokens if canvas.active else query.shape[0]
    if n:
        _scheduled_attention(attention, query[:n], key[:n], value[:n], output[:n])
    if n < query.shape[0]:
        heads = (query.shape[0] - n, -1, attention.head_dim)
        _canvas_attention(
            attention,
            query[n:].view(heads),
            key[n:].view(heads),
            value[n:].view(heads),
            output[n:].view(heads),
        )

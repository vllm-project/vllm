# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused partial RoPE, value scale and KV-cache update for MiMo-V2 on ROCm.

One Triton launch replaces the rotary embedding, the ``v * value_scale``
multiply and ``reshape_and_cache_flash`` of a MiMo-V2 attention layer. The
existing AITER ``fused_qk_rope_reshape_and_cache`` kernel does not apply: it
needs identical Q/K/V head sizes, a power-of-two head size and full rotary,
while MiMo-V2 has K/Q head size 192, V head size 128 and partial rotary.
"""

import torch

from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)


@triton.jit
def _rope_row(base, offs, d_mask, pos_off, cs_ptr, ROT: tl.constexpr):
    half: tl.constexpr = ROT // 2
    x = tl.load(base + offs, mask=d_mask, other=0.0).to(tl.float32)
    in_rot = offs < ROT
    first = offs < half
    partner = tl.where(first, offs + half, offs - half)
    xp = tl.load(base + partner, mask=in_rot & d_mask, other=0.0).to(tl.float32)
    j = tl.where(first, offs, offs - half)
    cos = tl.load(cs_ptr + pos_off + j, mask=in_rot, other=1.0).to(tl.float32)
    sin = tl.load(cs_ptr + pos_off + half + j, mask=in_rot, other=0.0).to(tl.float32)
    sign = tl.where(first, -1.0, 1.0)
    return tl.where(in_rot, x * cos + sign * xp * sin, x)


@triton.jit
def _rope_kv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    pos_ptr,
    cs_ptr,
    slot_ptr,
    q_out_ptr,
    kc_ptr,
    vc_ptr,
    k_scale_ptr,
    v_scale_ptr,
    value_mul,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_qot,
    stride_qoh,
    stride_kcb,
    stride_kcs,
    stride_kch,
    stride_vcb,
    stride_vcs,
    stride_vch,
    cs_stride,
    block_size,
    QH: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    ROT: tl.constexpr,
    BLOCK_D: tl.constexpr,
    FP8_MAX: tl.constexpr,
    QUANT: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    pos_off = tl.load(pos_ptr + t).to(tl.int64) * cs_stride
    offs = tl.arange(0, BLOCK_D)
    d_mask = offs < D
    if h < QH:
        q = _rope_row(
            q_ptr + t * stride_qt + h * stride_qh, offs, d_mask, pos_off, cs_ptr, ROT
        )
        out_ptr = q_out_ptr + t * stride_qot + h * stride_qoh + offs
        tl.store(out_ptr, q.to(q_out_ptr.dtype.element_ty), mask=d_mask)
        return
    kh = h - QH
    slot = tl.load(slot_ptr + t).to(tl.int64)
    if slot < 0:
        return
    blk = slot // block_size
    off = slot % block_size
    k = _rope_row(
        k_ptr + t * stride_kt + kh * stride_kh, offs, d_mask, pos_off, cs_ptr, ROT
    )
    # The unfused path rounds the rotated K and the scaled V to the model dtype.
    k = k.to(k_ptr.dtype.element_ty).to(tl.float32)
    offs_v = tl.arange(0, DV)
    v = tl.load(v_ptr + t * stride_vt + kh * stride_vh + offs_v).to(tl.float32)
    v = (v * value_mul).to(v_ptr.dtype.element_ty).to(tl.float32)
    if QUANT:
        k = tl.minimum(tl.maximum(k / tl.load(k_scale_ptr), -FP8_MAX), FP8_MAX)
        v = tl.minimum(tl.maximum(v / tl.load(v_scale_ptr), -FP8_MAX), FP8_MAX)
    k_ptrs = kc_ptr + blk * stride_kcb + off * stride_kcs + kh * stride_kch + offs
    v_ptrs = vc_ptr + blk * stride_vcb + off * stride_vcs + kh * stride_vch + offs_v
    tl.store(k_ptrs, k.to(kc_ptr.dtype.element_ty), mask=d_mask)
    tl.store(v_ptrs, v.to(vc_ptr.dtype.element_ty))


def rope_and_kv_cache_update(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    value_mul: float,
) -> torch.Tensor:
    """Rotate Q and K, scale V and write K and V into the KV cache.

    Args:
        query: ``[T, num_heads, head_size]``.
        key: ``[T, num_kv_heads, head_size]``.
        value: ``[T, num_kv_heads, head_size_v]``, ``head_size_v`` must be 128.
        positions: ``[T]`` token positions.
        cos_sin_cache: ``[max_pos, rotary_dim]``, cos then sin (neox style).
        key_cache: ``[num_blocks, block_size, num_kv_heads, head_size]``,
            fp8 or the model dtype; any strides.
        value_cache: ``[num_blocks, block_size, num_kv_heads, head_size_v]``.
        slot_mapping: ``[>=T]`` cache slot per token; ``-1`` skips the write.
        k_scale: fp32 scalar tensor, K quantization scale.
        v_scale: fp32 scalar tensor, V quantization scale.
        value_mul: model value scale applied to V before quantization.

    Returns:
        The rotated query, same shape and dtype as ``query``. ``key`` and
        ``value`` are not modified.

    """
    tokens, num_heads, head_size = query.shape
    num_kv_heads, head_size_v = value.shape[1:]
    rotary_dim = cos_sin_cache.shape[-1]
    assert key.shape[1:] == (num_kv_heads, head_size) and head_size_v == 128
    assert rotary_dim % 2 == 0 and rotary_dim <= head_size <= 256
    assert query.stride(-1) == key.stride(-1) == value.stride(-1) == 1
    quant = key_cache.dtype != query.dtype
    q_out = torch.empty_like(query)
    fp8_max = torch.finfo(key_cache.dtype).max if quant else 1.0
    _rope_kv_kernel[(tokens, num_heads + num_kv_heads)](
        query,
        key,
        value,
        positions,
        cos_sin_cache,
        slot_mapping,
        q_out,
        key_cache,
        value_cache,
        k_scale,
        v_scale,
        value_mul,
        query.stride(0),
        query.stride(1),
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        q_out.stride(0),
        q_out.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        cos_sin_cache.stride(0),
        key_cache.shape[1],
        QH=num_heads,
        D=head_size,
        DV=head_size_v,
        ROT=rotary_dim,
        BLOCK_D=triton.next_power_of_2(head_size),
        FP8_MAX=float(fp8_max),
        QUANT=quant,
        num_warps=2,
    )
    return q_out


def mimo_rope_kv_update(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    value_mul: float,
    layer_name: LayerNameType,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fetch the layer's KV cache from the forward context and update it.

    Returns an empty dummy tensor, passed to the attention op to keep the
    ordering with the cache write (as ``unified_kv_cache_update`` does), and
    the rotated query.
    """
    _, attn_layer, kv_cache, slot_mapping = get_attention_context(
        _resolve_layer_name(layer_name)
    )
    if slot_mapping is None:
        return query.new_empty(0), query.clone()
    key_cache, value_cache = attn_layer.impl._split_kv_cache(kv_cache)
    if key_cache.dtype == torch.uint8:
        fp8_dtype = current_platform.fp8_dtype()
        key_cache, value_cache = key_cache.view(fp8_dtype), value_cache.view(fp8_dtype)
    q_out = rope_and_kv_cache_update(
        query,
        key,
        value,
        positions,
        cos_sin_cache,
        key_cache,
        value_cache,
        slot_mapping,
        attn_layer._k_scale,
        attn_layer._v_scale,
        value_mul,
    )
    return query.new_empty(0), q_out


def mimo_rope_kv_update_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    value_mul: float,
    layer_name: LayerNameType,
) -> tuple[torch.Tensor, torch.Tensor]:
    return query.new_empty(0), torch.empty_like(query)


direct_register_custom_op(
    op_name="mimo_rope_kv_update",
    op_func=mimo_rope_kv_update,
    mutates_args=[],
    fake_impl=mimo_rope_kv_update_fake,
)


def attention_without_kv_update(
    attn: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache_dummy_dep: torch.Tensor,
) -> torch.Tensor:
    """``Attention.forward`` without its KV-cache update, which the fused op did."""
    query = query.reshape(query.shape[0], -1)
    if (
        attn.query_quant is not None
        and attn.impl.supports_quant_query_input
        and query.dtype != current_platform.fp8_dtype()
    ):
        query, _ = attn.query_quant(query, attn._q_scale)
    output = torch.empty(
        (query.shape[0], attn.num_heads * attn.head_size_v),
        dtype=key.dtype,
        device=query.device,
    )
    torch.ops.vllm.unified_attention_with_output(
        query.view(-1, attn.num_heads, attn.head_size),
        key.view(-1, attn.num_kv_heads, attn.head_size),
        value.view(-1, attn.num_kv_heads, attn.head_size_v),
        output.view(-1, attn.num_heads, attn.head_size_v),
        _encode_layer_name(attn.layer_name),
        kv_cache_dummy_dep=kv_cache_dummy_dep,
    )
    return output

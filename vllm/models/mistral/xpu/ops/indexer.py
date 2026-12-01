# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# XPU copy of vllm/models/mistral/nvidia/ops/indexer.py (2cbf899168).
"""DSA indexer Q/K epilogues.

Q: SSMax, optional RoPE and per-head UE8M0 FP8 quantization in one launch,
with the quantization scale folded into the head weights (extends
`fused_indexer_q_rope_quant` from `sparse_attn_indexer`).
K: fp32 LayerNorm and optional RoPE in one launch, optionally quantized and
written straight to the paged FP8 indexer cache.
The Q launch can also clear the top-k buffer rows that the indexer fills.

The indexer layout is `[rope | nope]`. Intermediate roundings match the
unfused path.

Adapted for XPU: both kernels have a tensor-descriptor path (`USE_TD`, RFC
https://github.com/vllm-project/vllm/issues/42545) next to the pointer path,
computing the same values in the same order. Q loads and stores its
`[heads, dims]` rope/nope tiles through descriptors; K loads its row (and
stores it when not writing the cache) through one, and takes the interleaved
RoPE partner from the loaded row instead of a second gather. Position,
weight and cache accesses stay pointer accesses (gathered or scattered per
token). The NoPE variant of Q takes the descriptor path only on request
(`indexer_q_launch_path`). Q autotunes its warp count
(`autotune.autotune_warps`), the source's first; K keeps the source's launch
config, since the warp count changes the order of its LayerNorm reduction.
"""

import torch

from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
)
from vllm.models.deepseek_v32.common.kernels import (
    _FP8_DTYPE,
    _FP8_MAX,
    _USE_FNUZ,
    _fp8_quant_and_cache_write,
)
from vllm.models.mistral.xpu.ops.ssmax import (
    _join_pairs,
    _round_bf16,
    _split_pairs,
    _ssmax_scale,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import mqa_logits_use_mx_scales

from .autotune import autotune_warps, token_bucket
from .platform import launch_path


@triton.jit(do_not_specialize=["token_bucket"])
def _indexer_q_kernel(
    positions_ptr,
    q_ptr,
    q_s0,
    q_s1,
    cos_sin_cache_ptr,
    cache_stride,
    q_fp8_ptr,
    q_fp8_s0,
    q_fp8_s1,
    weights_ptr,
    weights_s0,
    weights_s1,
    weights_out_ptr,
    weights_out_s0,
    weights_out_s1,
    softmax_scale,
    head_scale,
    log_pos_ptr,
    s_ptr,
    b_ptr,
    topk_ptr,
    topk_stride,
    token_bucket,
    fp8_min: tl.constexpr,
    fp8_max: tl.constexpr,
    clear_topk: tl.constexpr,
    topk_tokens: tl.constexpr,
    topk_block: tl.constexpr,
    is_neox: tl.constexpr,
    apply_rope: tl.constexpr,
    num_heads: tl.constexpr,
    heads_block: tl.constexpr,
    head_dim: tl.constexpr,
    dim_block: tl.constexpr,
    half_rope_dim: tl.constexpr,
    rope_block: tl.constexpr,
    nope_block: tl.constexpr,
    USE_TD: tl.constexpr,
):
    # One program per token, covering all heads; one UE8M0 scale per head.
    token = tl.program_id(0).to(tl.int64)
    heads = tl.arange(0, heads_block)
    head_mask = heads < num_heads
    q_base = q_ptr + token * q_s0 + heads[:, None] * q_s1
    out_base = q_fp8_ptr + token * q_fp8_s0 + heads[:, None] * q_fp8_s1
    out_dtype = q_fp8_ptr.dtype.element_ty
    scale = _ssmax_scale(
        log_pos_ptr, s_ptr, b_ptr, token + heads * 0, heads, head_mask
    )[:, None]

    if USE_TD:
        # The launcher checks that the rope/nope (or full-head) tiles cover the
        # head exactly, and interleaved RoPE pairs.
        q_row = q_ptr + token * q_s0
        out_row = q_fp8_ptr + token * q_fp8_s0
        rope_width: tl.constexpr = 2 * rope_block if apply_rope else dim_block
        q_rope_desc = tl.make_tensor_descriptor(
            q_row,
            shape=[num_heads, head_dim],
            strides=[q_s1, 1],
            block_shape=[heads_block, rope_width],
        )
        out_rope_desc = tl.make_tensor_descriptor(
            out_row,
            shape=[num_heads, head_dim],
            strides=[q_fp8_s1, 1],
            block_shape=[heads_block, rope_width],
        )
        q_nope_desc = tl.make_tensor_descriptor(
            q_row,
            shape=[num_heads, head_dim],
            strides=[q_s1, 1],
            block_shape=[heads_block, nope_block],
        )
        out_nope_desc = tl.make_tensor_descriptor(
            out_row,
            shape=[num_heads, head_dim],
            strides=[q_fp8_s1, 1],
            block_shape=[heads_block, nope_block],
        )

    if apply_rope:
        offs = tl.arange(0, rope_block)
        rope_mask = head_mask[:, None] & (offs < half_rope_dim)[None, :]
        if is_neox:
            x0_offs = offs[None, :]
            x1_offs = half_rope_dim + offs[None, :]
        else:
            x0_offs = offs[None, :] * 2
            x1_offs = offs[None, :] * 2 + 1
        if USE_TD:
            x0, x1 = _split_pairs(
                q_rope_desc.load([0, 0]).to(tl.float32),
                heads_block,
                rope_block,
            )
        else:
            x0 = tl.load(q_base + x0_offs, mask=rope_mask, other=0.0)
            x1 = tl.load(q_base + x1_offs, mask=rope_mask, other=0.0)
            x0 = x0.to(tl.float32)
            x1 = x1.to(tl.float32)
        x0 = _round_bf16(x0 * scale)
        x1 = _round_bf16(x1 * scale)
        pos = tl.load(positions_ptr + token)
        cache_row = cos_sin_cache_ptr + pos * cache_stride
        cs_mask = offs < half_rope_dim
        cos = tl.load(cache_row + offs, mask=cs_mask, other=1.0).to(tl.float32)
        sin = tl.load(cache_row + half_rope_dim + offs, mask=cs_mask, other=0.0)
        cos = cos[None, :]
        sin = sin.to(tl.float32)[None, :]
        r0 = _round_bf16(tl.fma(x0, cos, -(x1 * sin)))
        r1 = _round_bf16(tl.fma(x1, cos, x0 * sin))

        nope_offs = 2 * half_rope_dim + tl.arange(0, nope_block)[None, :]
        nope_mask = head_mask[:, None] & (nope_offs < head_dim)
        if USE_TD:
            q_nope = q_nope_desc.load([0, 2 * half_rope_dim])
        else:
            q_nope = tl.load(q_base + nope_offs, mask=nope_mask, other=0.0)
        q_nope = _round_bf16(q_nope.to(tl.float32) * scale)
        amax = tl.maximum(
            tl.maximum(tl.max(tl.abs(r0), axis=1), tl.max(tl.abs(r1), axis=1)),
            tl.max(tl.abs(q_nope), axis=1),
        )
        # Same scale formula as fused_indexer_q_rope_quant.
        q_scale = tl.math.exp2(
            tl.ceil(tl.log2(tl.maximum(amax, 1e-10) * (1.0 / fp8_max)))
        )
        inv = q_scale[:, None]
        o0 = tl.clamp(r0 / inv, fp8_min, fp8_max).to(out_dtype)
        o1 = tl.clamp(r1 / inv, fp8_min, fp8_max).to(out_dtype)
        o_nope = tl.clamp(q_nope / inv, fp8_min, fp8_max).to(out_dtype)
        if USE_TD:
            out_rope_desc.store([0, 0], _join_pairs(o0, o1, heads_block, rope_block))
            out_nope_desc.store([0, 2 * half_rope_dim], o_nope)
        else:
            tl.store(out_base + x0_offs, o0, mask=rope_mask)
            tl.store(out_base + x1_offs, o1, mask=rope_mask)
            tl.store(out_base + nope_offs, o_nope, mask=nope_mask)
    else:
        offs = tl.arange(0, dim_block)[None, :]
        mask = head_mask[:, None] & (offs < head_dim)
        if USE_TD:
            x = q_rope_desc.load([0, 0]).to(tl.float32)
        else:
            x = tl.load(q_base + offs, mask=mask, other=0.0).to(tl.float32)
        x = _round_bf16(x * scale)
        amax = tl.max(tl.abs(x), axis=1)
        # Same scale formula as the per_token_group_fp8_quant CUDA op.
        q_scale = tl.math.exp2(
            tl.ceil(tl.log2(tl.maximum(tl.div_rn(amax, fp8_max), 1e-10)))
        )
        o = tl.clamp(x / q_scale[:, None], fp8_min, fp8_max).to(out_dtype)
        if USE_TD:
            out_rope_desc.store([0, 0], o)
        else:
            tl.store(out_base + offs, o, mask=mask)

    weight = tl.load(
        weights_ptr + token * weights_s0 + heads * weights_s1, mask=head_mask
    )
    tl.store(
        weights_out_ptr + token * weights_out_s0 + heads * weights_out_s1,
        weight.to(tl.float32) * q_scale * softmax_scale * head_scale,
        mask=head_mask,
    )
    if clear_topk:
        topk_offs = tl.arange(0, topk_block)
        tl.store(
            topk_ptr + token * topk_stride + topk_offs,
            -1,
            mask=topk_offs < topk_tokens,
        )


_indexer_q_kernel_tuned = autotune_warps(
    4,
    (8, 2),
    key=[
        "num_heads",
        "head_dim",
        "half_rope_dim",
        "is_neox",
        "apply_rope",
        "clear_topk",
        "topk_tokens",
        "USE_TD",
    ],
)(_indexer_q_kernel)


def indexer_q_launch_path(
    use_td: bool | None, apply_rope: bool, *tensors: torch.Tensor
) -> tuple[bool, bool]:
    """`platform.launch_path` of `fused_indexer_q_ssmax_rope_quant`, except
    that without RoPE (NoPE layers) the descriptor path is opt-in: unset
    `use_td` takes it only with `VLLM_TRITON_USE_TD=1`."""
    td, tuned = launch_path(use_td, *tensors)
    if use_td is None and not apply_rope:
        # FIXME(triton-xpu): the descriptor path of the NoPE variant measured
        # 1.16-1.53x slower than the pointer path (autotuned on both sides) on
        # an Arc Pro B70, although the same tile loads and stores alone take
        # the same time either way. Default it back to `launch_path` once
        # https://github.com/intel/intel-xpu-backend-for-triton/issues/9092
        # is fixed.
        from vllm import envs

        td = td and envs.VLLM_TRITON_USE_TD is True
    return td, tuned


def fused_indexer_q_ssmax_rope_quant(
    positions: torch.Tensor,
    q: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    weights: torch.Tensor,
    log_positions: torch.Tensor,
    s: torch.Tensor,
    b: torch.Tensor,
    softmax_scale: float,
    head_scale: float,
    is_neox: bool,
    topk_indices: torch.Tensor | None = None,
    use_td: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP8 `q` `[T, H, D]` and fp32 `weights * q_scale * scales`.

    SSMax is applied first, then RoPE on the leading `cos_sin_cache.shape[1]`
    dims (skipped if `cos_sin_cache` is None), then one UE8M0 scale per head.
    Rows `[:T]` of `topk_indices`, if given, are filled with -1. `use_td`
    pins the path and the fixed launch config (tests, benchmarks; see
    `platform.launch_path`).
    """
    assert current_platform.is_xpu()
    assert q.dtype == torch.bfloat16 and q.stride(-1) == 1
    num_tokens, num_heads, head_dim = q.shape
    assert weights.shape == (num_tokens, num_heads)
    assert log_positions.shape == (num_tokens,)
    assert s.shape == b.shape == (num_heads,)
    rope_dim = 0 if cos_sin_cache is None else cos_sin_cache.shape[1]
    assert 0 <= rope_dim <= head_dim and rope_dim % 2 == 0
    if topk_indices is not None:
        assert topk_indices.dtype == torch.int32 and topk_indices.stride(-1) == 1
        assert topk_indices.shape[0] >= num_tokens
    topk_tokens = 0 if topk_indices is None else topk_indices.shape[1]

    q_fp8 = torch.empty_like(q, dtype=current_platform.fp8_dtype())
    weights_out = torch.empty_like(weights, dtype=torch.float32)
    if num_tokens == 0:
        return q_fp8, weights_out
    fp8_min, fp8_max = get_fp8_min_max()
    half_rope_dim = rope_dim // 2
    rope_block = triton.next_power_of_2(max(half_rope_dim, 1))
    nope_block = triton.next_power_of_2(max(head_dim - rope_dim, 1))
    dim_block = triton.next_power_of_2(head_dim)
    # Descriptor tiles must cover the head exactly.
    if rope_dim > 0:
        exact = (
            rope_block == half_rope_dim
            and nope_block == head_dim - rope_dim
            and not is_neox
        )
    else:
        exact = dim_block == head_dim
    assert exact or not use_td
    td, tuned = indexer_q_launch_path(use_td, rope_dim > 0, q, q_fp8)
    kernel = _indexer_q_kernel_tuned if tuned else _indexer_q_kernel
    launch = {} if tuned else {"num_warps": 4}
    kernel[(num_tokens,)](
        positions,
        q,
        q.stride(0),
        q.stride(1),
        q if cos_sin_cache is None else cos_sin_cache,
        0 if cos_sin_cache is None else cos_sin_cache.stride(0),
        q_fp8,
        q_fp8.stride(0),
        q_fp8.stride(1),
        weights,
        weights.stride(0),
        weights.stride(1),
        weights_out,
        weights_out.stride(0),
        weights_out.stride(1),
        softmax_scale,
        head_scale,
        log_positions,
        s,
        b,
        weights if topk_indices is None else topk_indices,
        0 if topk_indices is None else topk_indices.stride(0),
        token_bucket(num_tokens),
        fp8_min=fp8_min,
        fp8_max=fp8_max,
        clear_topk=topk_indices is not None,
        topk_tokens=topk_tokens,
        topk_block=triton.next_power_of_2(max(topk_tokens, 1)),
        is_neox=is_neox,
        apply_rope=rope_dim > 0,
        num_heads=num_heads,
        heads_block=triton.next_power_of_2(num_heads),
        head_dim=head_dim,
        dim_block=dim_block,
        half_rope_dim=half_rope_dim,
        rope_block=rope_block,
        nope_block=nope_block,
        USE_TD=td and exact,
        **launch,
    )
    return q_fp8, weights_out


@triton.jit(do_not_specialize=["num_tokens", "num_slots"])
def _indexer_k_kernel(
    positions_ptr,
    num_tokens,
    k_ptr,
    k_stride,
    w_ptr,
    b_ptr,
    eps,
    cos_sin_cache_ptr,
    cache_stride,
    out_ptr,
    out_stride,
    slot_mapping_ptr,
    num_slots,
    cache_ptr,
    cache_scale_ptr,
    cache_block_size,
    cache_block_stride,
    head_dim: tl.constexpr,
    block: tl.constexpr,
    half_rope_dim: tl.constexpr,
    is_neox: tl.constexpr,
    apply_rope: tl.constexpr,
    write_cache: tl.constexpr,
    mx_scale: tl.constexpr,
    fp8_max: tl.constexpr,
    use_fnuz: tl.constexpr,
    USE_TD: tl.constexpr,
):
    pid = tl.program_id(0)  # int32 descriptor coordinate
    token = pid.to(tl.int64)
    offs = tl.arange(0, block)
    mask = offs < head_dim
    if USE_TD:
        # The launcher checks block == head_dim and, with RoPE, interleaved
        # pairs (the partner is the neighbour within the loaded row).
        k_desc = tl.make_tensor_descriptor(
            k_ptr,
            shape=[num_tokens, head_dim],
            strides=[k_stride, 1],
            block_shape=[1, block],
        )
        x = tl.reshape(k_desc.load([pid, 0]), [block]).to(tl.float32)
    else:
        x = tl.load(k_ptr + token * k_stride + offs, mask=mask, other=0.0)
        x = x.to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask).to(tl.float32)
    mean = tl.sum(x, axis=0) / head_dim
    diff = tl.where(mask, x - mean, 0.0)
    rstd = tl.rsqrt(tl.sum(diff * diff, axis=0) / head_dim + eps)
    normed = _round_bf16((x - mean) * rstd * w + b)

    if apply_rope:
        in_rope = offs < 2 * half_rope_dim
        if is_neox:
            cos_idx = offs % half_rope_dim
            partner = tl.where(
                offs < half_rope_dim, offs + half_rope_dim, offs - half_rope_dim
            )
            sign = tl.where(offs < half_rope_dim, -1.0, 1.0)
        else:
            cos_idx = offs // 2
            partner = offs ^ 1
            sign = tl.where(offs % 2 == 0, -1.0, 1.0)
        partner = tl.where(in_rope, partner, offs)
        pos = tl.load(positions_ptr + token)
        cache_row = cos_sin_cache_ptr + pos * cache_stride
        cos = tl.load(cache_row + cos_idx, mask=in_rope, other=1.0).to(tl.float32)
        sin = tl.load(cache_row + half_rope_dim + cos_idx, mask=in_rope, other=0.0).to(
            tl.float32
        )
        if USE_TD:
            # The same values as the gather below: normed[offs ^ 1].
            even, odd = _split_pairs(normed, 0, block // 2)
            normed_p = _join_pairs(odd, even, 0, block // 2)
        else:
            xp = tl.load(k_ptr + token * k_stride + partner, mask=mask, other=0.0)
            wp = tl.load(w_ptr + partner, mask=mask).to(tl.float32)
            bp = tl.load(b_ptr + partner, mask=mask).to(tl.float32)
            normed_p = _round_bf16((xp.to(tl.float32) - mean) * rstd * wp + bp)
        roped = tl.fma(normed, cos, sign * normed_p * sin)
        normed = tl.where(in_rope, roped, normed)

    normed = _round_bf16(normed)
    if write_cache:
        # Same rounding as quantizing the bf16 K with indexer_k_quant_and_cache.
        slot = tl.load(slot_mapping_ptr + token, mask=token < num_slots, other=-1)
        if slot >= 0:
            _fp8_quant_and_cache_write(
                tl.where(mask, normed, 0.0),
                mask,
                slot,
                cache_ptr,
                cache_scale_ptr,
                cache_block_size,
                cache_block_stride,
                offs,
                head_dim,
                False,
                1,
                1,
                mx_scale,
                fp8_max,
                use_fnuz,
            )
    elif USE_TD:
        out_desc = tl.make_tensor_descriptor(
            out_ptr,
            shape=[num_tokens, head_dim],
            strides=[out_stride, 1],
            block_shape=[1, block],
        )
        out_desc.store([pid, 0], tl.reshape(normed.to(tl.bfloat16), [1, block]))
    else:
        tl.store(out_ptr + token * out_stride + offs, normed.to(tl.bfloat16), mask=mask)


def _launch_indexer_k(
    positions: torch.Tensor,
    k: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor | None,
    is_neox: bool,
    out: torch.Tensor | None,
    slot_mapping: torch.Tensor | None,
    kv_cache: torch.Tensor | None,
    use_td: bool | None,
) -> None:
    assert k.ndim == 2 and k.stride(-1) == 1 and k.dtype == torch.bfloat16
    num_tokens, head_dim = k.shape
    assert positions.shape == (num_tokens,)
    assert weight.shape == bias.shape == (head_dim,)
    rope_dim = 0 if cos_sin_cache is None else cos_sin_cache.shape[1]
    assert 0 <= rope_dim <= head_dim and rope_dim % 2 == 0
    if num_tokens == 0:
        return
    write_cache = kv_cache is not None
    mx_scale = False
    cache = cache_scale = k
    cache_block_size, cache_block_stride = 1, 0
    if kv_cache is not None:
        assert slot_mapping is not None and slot_mapping.ndim == 1
        # [num_blocks, block_size, head_dim + 4] bytes; a block holds the FP8
        # values of its tokens, then their scales (fp32, or 4 packed UE8M0
        # bytes where the MQA logits kernels take MX scales).
        assert kv_cache.ndim == 3 and kv_cache.shape[2] == head_dim + 4
        assert kv_cache.stride(2) == 1 and kv_cache.stride(1) == kv_cache.shape[2]
        mx_scale = mqa_logits_use_mx_scales()
        cache_u8 = kv_cache.view(torch.uint8)
        scale_dtype = torch.int32 if mx_scale else torch.float32
        cache, cache_scale = cache_u8.view(_FP8_DTYPE), cache_u8.view(scale_dtype)
        cache_block_size, cache_block_stride = kv_cache.shape[1], kv_cache.stride(0)
    block = triton.next_power_of_2(head_dim)
    # One exact row tile; RoPE partners must be interleaved neighbours.
    exact = block == head_dim and (rope_dim == 0 or not is_neox)
    assert exact or not use_td
    td, _ = launch_path(use_td, k, out)
    _indexer_k_kernel[(num_tokens,)](
        positions,
        num_tokens,
        k,
        k.stride(0),
        weight,
        bias,
        eps,
        k if cos_sin_cache is None else cos_sin_cache,
        0 if cos_sin_cache is None else cos_sin_cache.stride(0),
        k if out is None else out,
        0 if out is None else out.stride(0),
        positions if slot_mapping is None else slot_mapping,
        0 if slot_mapping is None else slot_mapping.shape[0],
        cache,
        cache_scale,
        cache_block_size,
        cache_block_stride,
        head_dim=head_dim,
        block=block,
        half_rope_dim=max(rope_dim // 2, 1),
        is_neox=is_neox,
        apply_rope=rope_dim > 0,
        write_cache=write_cache,
        mx_scale=mx_scale,
        fp8_max=_FP8_MAX,
        use_fnuz=_USE_FNUZ,
        USE_TD=td and exact,
        num_warps=1,
    )


def fused_indexer_k_norm_rope(
    positions: torch.Tensor,
    k: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor | None,
    is_neox: bool,
    use_td: bool | None = None,
) -> torch.Tensor:
    """Return `rope(LayerNorm_fp32(k))` in `k.dtype`; `k` is `[T, D]`.

    RoPE covers the leading `cos_sin_cache.shape[1]` dims (skipped if
    `cos_sin_cache` is None). `use_td` pins the path (tests, benchmarks; see
    `platform.launch_path`).
    """
    out = torch.empty_like(k, memory_format=torch.contiguous_format)
    _launch_indexer_k(
        positions,
        k,
        weight,
        bias,
        eps,
        cos_sin_cache,
        is_neox,
        out,
        None,
        None,
        use_td,
    )
    return out


def fused_indexer_k_norm_rope_cache_write(
    positions: torch.Tensor,
    k: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor | None,
    is_neox: bool,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    use_td: bool | None = None,
) -> None:
    """Write `rope(LayerNorm_fp32(k))` to the paged FP8 indexer cache, as
    `indexer_k_quant_and_cache` does with the bf16 result (UE8M0 scale per
    128-dim row; tokens past `slot_mapping` or with a negative slot are
    skipped). `use_td` as in `fused_indexer_k_norm_rope`."""
    _launch_indexer_k(
        positions,
        k,
        weight,
        bias,
        eps,
        cos_sin_cache,
        is_neox,
        None,
        slot_mapping,
        kv_cache,
        use_td,
    )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo per-head QK RMSNorm fused with interleaved RoPE."""

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit(do_not_specialize=["num_tokens"])
def _qk_norm_rope_kernel(
    qkv_ptr,
    qkv_stride,
    positions_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    cos_sin_stride,
    q_out_ptr,
    k_out_ptr,
    num_tokens,
    eps,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    head = tl.program_id(1)
    is_q = head < NUM_Q_HEADS
    half: tl.constexpr = HEAD_DIM // 2
    pairs = tl.arange(0, half)[None, :]
    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = tokens < num_tokens
    mask = token_mask[:, None]
    tok64 = tokens.to(tl.int64)[:, None]
    # RoPE rotates interleaved pairs (2i, 2i + 1).
    row = qkv_ptr + tok64 * qkv_stride + head * HEAD_DIM + 2 * pairs
    x0 = tl.load(row, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(row + 1, mask=mask, other=0.0).to(tl.float32)
    w_ptr = tl.where(is_q, q_weight_ptr, k_weight_ptr) + 2 * pairs
    w0 = tl.load(w_ptr).to(tl.float32)
    w1 = tl.load(w_ptr + 1).to(tl.float32)
    sum_sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)
    rms = tl.sqrt(sum_sq / HEAD_DIM + eps)[:, None]
    out_ty = q_out_ptr.dtype.element_ty
    n0 = (x0 / rms * w0).to(out_ty).to(tl.float32)
    n1 = (x1 / rms * w1).to(out_ty).to(tl.float32)
    pos = tl.load(positions_ptr + tokens, mask=token_mask, other=0)
    cs = cos_sin_ptr + pos.to(tl.int64)[:, None] * cos_sin_stride + pairs
    cos = tl.load(cs, mask=mask, other=0.0).to(tl.float32)
    sin = tl.load(cs + half, mask=mask, other=0.0).to(tl.float32)
    r0 = n0 * cos - n1 * sin
    n1 = n1 * cos + n0 * sin
    n0 = r0
    q_out = q_out_ptr + (tok64 * NUM_Q_HEADS + head) * HEAD_DIM + 2 * pairs
    k_head = head - NUM_Q_HEADS
    k_out = k_out_ptr + (tok64 * NUM_KV_HEADS + k_head) * HEAD_DIM + 2 * pairs
    tl.store(q_out, n0.to(out_ty), mask=mask & is_q)
    tl.store(q_out + 1, n1.to(out_ty), mask=mask & is_q)
    tl.store(k_out, n0.to(out_ty), mask=mask & ~is_q)
    tl.store(k_out + 1, n1.to(out_ty), mask=mask & ~is_q)


def _qk_norm_rope_impl(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
) -> None:
    num_tokens = qkv.shape[0]
    if num_tokens == 0:
        return
    head_dim = q_weight.shape[0]
    num_q_heads = q_out.shape[-1] // head_dim
    num_kv_heads = k_out.shape[-1] // head_dim
    assert qkv.stride(-1) == 1
    assert head_dim & (head_dim - 1) == 0, "head_dim must be a power of two"
    assert cos_sin_cache.device == qkv.device
    assert cos_sin_cache.shape[-1] == head_dim, "partial RoPE unsupported"
    block_t = 16
    grid = (triton.cdiv(num_tokens, block_t), num_q_heads + num_kv_heads)
    _qk_norm_rope_kernel[grid](
        qkv,
        qkv.stride(0),
        positions,
        q_weight,
        k_weight,
        cos_sin_cache,
        cos_sin_cache.stride(0),
        q_out,
        k_out,
        num_tokens,
        eps,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        BLOCK_T=block_t,
        num_warps=4,
    )


def _qk_norm_rope_fake(*args, **kwargs) -> None:
    return None


direct_register_custom_op(
    op_name="ergo_qk_norm_rope",
    op_func=_qk_norm_rope_impl,
    mutates_args=["q_out", "k_out"],
    fake_impl=_qk_norm_rope_fake,
)


def qk_norm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head q/k RMSNorm, then interleaved-pair RoPE, per head in fp32:

    `n = x / sqrt(mean(x²) + eps) * weight` rounded to `qkv`'s dtype, then
    `(n[2i], n[2i+1])` rotated in fp32 by `cos_sin_cache[position]`
    (`[cos | sin]`, each `head_dim // 2` wide, read in the cache's dtype) and
    rounded once.

    Args:
        qkv: `[T, (Hq + 2 * Hkv) * D]`, unit stride in the last dim.
        positions: int64 positions; only the first `T` are read.
        q_weight: `[D]` q norm weight.
        k_weight: `[D]` k norm weight.
        eps: RMSNorm epsilon.
        cos_sin_cache: `[max_position, D]`.
        num_q_heads: Hq.
        num_kv_heads: Hkv.

    Returns:
        q `[T, Hq * D]` and k `[T, Hkv * D]` in `qkv`'s dtype.

    """
    head_dim = q_weight.shape[0]
    num_tokens = qkv.shape[0]
    q_out = qkv.new_empty(num_tokens, num_q_heads * head_dim)
    k_out = qkv.new_empty(num_tokens, num_kv_heads * head_dim)
    torch.ops.vllm.ergo_qk_norm_rope(
        qkv, positions, q_weight, k_weight, cos_sin_cache, eps, q_out, k_out
    )
    return q_out, k_out

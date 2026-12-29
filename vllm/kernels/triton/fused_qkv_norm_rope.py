# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused QKV split + per-head RMSNorm + neox RoPE, one program per head row."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["qkv_stride"])
def _fused_qkv_norm_rope_kernel(
    qkv_ptr,
    q_weight_ptr,
    k_weight_ptr,
    pos_ptr,
    cos_sin_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    qkv_stride,
    eps,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
):
    HALF: tl.constexpr = D // 2
    ROWS: tl.constexpr = HQ + 2 * HKV
    dtype = qkv_ptr.dtype.element_ty
    pid = tl.program_id(0).to(tl.int64)
    token = pid // ROWS
    row = pid % ROWS
    row_ptr = qkv_ptr + token * qkv_stride + row * D

    vals = tl.load(row_ptr + tl.arange(0, D)).to(tl.float32)
    inv_rms = 1.0 / tl.sqrt(tl.sum(vals * vals) / D + eps)

    if row >= HQ + HKV:
        out_ptr = v_out_ptr + (token * HKV + row - HQ - HKV) * D
        tl.store(out_ptr + tl.arange(0, D), (vals * inv_rms).to(dtype))
    else:
        if row < HQ:
            weight_ptr = q_weight_ptr
            out_ptr = q_out_ptr + (token * HQ + row) * D
        else:
            weight_ptr = k_weight_ptr
            out_ptr = k_out_ptr + (token * HKV + row - HQ) * D
        half = tl.arange(0, HALF)
        x = tl.load(row_ptr + half).to(tl.float32) * inv_rms
        y = tl.load(row_ptr + HALF + half).to(tl.float32) * inv_rms
        x = x * tl.load(weight_ptr + half).to(tl.float32)
        y = y * tl.load(weight_ptr + HALF + half).to(tl.float32)
        # The unfused path rotates the normalized value after rounding it.
        x = x.to(dtype).to(tl.float32)
        y = y.to(dtype).to(tl.float32)
        cs_ptr = cos_sin_ptr + tl.load(pos_ptr + token) * D
        cos = tl.load(cs_ptr + half).to(tl.float32)
        sin = tl.load(cs_ptr + HALF + half).to(tl.float32)
        tl.store(out_ptr + half, (x * cos - y * sin).to(dtype))
        tl.store(out_ptr + HALF + half, (y * cos + x * sin).to(dtype))


def fused_qkv_norm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bitwise equal to `rms_norm_batch_invariant` followed by the vllm_c RoPE."""
    lead = qkv.shape[:-1]
    qkv = qkv.reshape(positions.numel(), -1)
    num_tokens = qkv.shape[0]
    rows = num_heads + 2 * num_kv_heads
    assert head_dim in (256, 512) and cos_sin_cache.shape[1] == head_dim
    assert qkv.stride(1) == 1 and qkv.shape[1] >= rows * head_dim
    q = qkv.new_empty(num_tokens, num_heads * head_dim)
    k = qkv.new_empty(num_tokens, num_kv_heads * head_dim)
    v = qkv.new_empty(num_tokens, num_kv_heads * head_dim)
    _fused_qkv_norm_rope_kernel[(num_tokens * rows,)](
        qkv,
        q_weight,
        k_weight,
        positions,
        cos_sin_cache,
        q,
        k,
        v,
        qkv.stride(0),
        eps,
        HQ=num_heads,
        HKV=num_kv_heads,
        D=head_dim,
        # 8 lanes per thread reproduces rms_norm_batch_invariant's sum order.
        num_warps=head_dim // 256,
    )
    return q.view(*lead, -1), k.view(*lead, -1), v.view(*lead, -1)

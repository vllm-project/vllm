# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for `SPARSE_MQA` (head dim 256, BF16 and `fp8_ds_mla` KV).

Provides Triton sparse MQA kernels:
- `triton_sparse_mqa_fwd`: BF16 `[K (256) | V (256)]` rows.
- `triton_sparse_mqa_fp8_fwd`: 528-byte `fp8_ds_mla` rows
  `[K e4m3 (256) | V e4m3 (256) | 4 fp32 power-of-two scales]`.
- `triton_sparse_mqa_fp8_gather_bf16`: exact dequantization of selected FP8
  rows into a BF16 `[K | V]` prefill workspace.

Both attention kernels support 1..128 query heads, `topk_length` early exit,
`-1` / out-of-range index masking (never reading masked KV rows), split-K for
decode parallelism, and natural-log LSE output with `+inf` on empty rows
(the convention of MLA's decode-context-parallel LSE combine).
"""

import functools

import torch

from vllm.models.mistral.mistral_large5.xpu.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
)
from vllm.triton_utils import LOG2E, LOGE2, tl, triton
from vllm.utils.platform_utils import num_compute_units

_HEAD_DIM = 256
_GROUP_SIZE = 128
_MAX_NUM_HEADS = 128

_BLOCK_N = 64
_MERGE_BLOCK_DV = 128
_KV_SPLITS_CANDIDATES = (1, 2, 4, 8, 16)
_MIN_TOPK_PER_SPLIT = 128
_MIN_TOPK_PER_EXTRA_SPLIT = 256


@triton.jit
def _online_softmax_update(
    qk: tl.tensor,
    mask_h: tl.tensor,
    mask_kv: tl.tensor,
    e_max: tl.tensor,
    e_sum: tl.tensor,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    """Exact online-softmax step in base-2 without a finite logit sentinel."""
    qk = tl.where(mask_h[:, None] & mask_kv[None, :], qk, -float("inf"))
    tile_max = tl.max(qk, axis=1)
    n_e_max = tl.maximum(tile_max, e_max)
    # Guard `-inf - (-inf) = NaN` when both `e_max` and the entire tile are -inf.
    safe_max = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)
    re_scale = tl.exp2(e_max - safe_max)
    p = tl.where(
        mask_h[:, None] & mask_kv[None, :], tl.exp2(qk - safe_max[:, None]), 0.0
    )
    e_sum = e_sum * re_scale + tl.sum(p, axis=1)
    return p, re_scale, n_e_max, e_sum


@triton.jit
def _compute_bf16_tile(
    q_ptr: tl.tensor,
    kv_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    cur_q: tl.tensor,
    cur_head: tl.tensor,
    mask_h: tl.tensor,
    split_start: tl.tensor,
    loop_end: tl.tensor,
    seq_kv: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    sm_scale_log2: tl.tensor,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor, tl.tensor]:
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(
        q_ptr
        + cur_q * stride_q_token
        + cur_head[:, None] * stride_q_head
        + offs_d[None, :],
        mask=mask_h[:, None],
        other=0.0,
    )

    e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, HEAD_DIM], dtype=tl.float32)

    idx_base = indices_ptr + cur_q * stride_indices_token
    for start in range(split_start, loop_end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < loop_end
        indices = tl.load(idx_base + offs_n, mask=mask_n, other=-1)
        mask_kv = mask_n & (indices >= 0) & (indices < seq_kv)
        row_offs = indices.to(tl.int64) * stride_kv_token

        k = tl.load(
            kv_ptr + row_offs[None, :] + offs_d[:, None],
            mask=mask_kv[None, :],
            other=0.0,
        )
        qk = tl.dot(q, k) * sm_scale_log2
        p, re_scale, e_max, e_sum = _online_softmax_update(
            qk, mask_h, mask_kv, e_max, e_sum
        )

        v = tl.load(
            kv_ptr + row_offs[:, None] + (HEAD_DIM + offs_d)[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        )
        acc = acc * re_scale[:, None] + tl.dot(p.to(q.dtype), v)

    return acc, e_max, e_sum


@triton.jit
def _compute_fp8_tile(
    q_ptr: tl.tensor,
    kv_fp8_ptr: tl.tensor,
    kv_u8_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    cur_q: tl.tensor,
    cur_head: tl.tensor,
    mask_h: tl.tensor,
    split_start: tl.tensor,
    loop_end: tl.tensor,
    seq_kv: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    sm_scale_log2: tl.tensor,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    """Direct FP8 `fp8_ds_mla` sparse MQA loop.

    Each 528-byte row holds `[K0(128) | K1(128) | V0(128) | V1(128) | 4 fp32
    power-of-two scales]`. Factoring each 128-element group's scalar scale out
    of the dot product avoids per-element dequantization of K and V tiles while
    preserving exact power-of-two scaling.
    """
    offs_g = tl.arange(0, GROUP_SIZE)
    q_base = q_ptr + cur_q * stride_q_token + cur_head[:, None] * stride_q_head
    q0 = tl.load(q_base + offs_g[None, :], mask=mask_h[:, None], other=0.0)
    q1 = tl.load(
        q_base + (GROUP_SIZE + offs_g)[None, :], mask=mask_h[:, None], other=0.0
    )

    e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_H, GROUP_SIZE], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_H, GROUP_SIZE], dtype=tl.float32)

    idx_base = indices_ptr + cur_q * stride_indices_token
    for start in range(split_start, loop_end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < loop_end
        indices = tl.load(idx_base + offs_n, mask=mask_n, other=-1)
        mask_kv = mask_n & (indices >= 0) & (indices < seq_kv)
        row_offs = indices.to(tl.int64) * stride_kv_token

        scale_base = kv_u8_ptr + row_offs + 4 * GROUP_SIZE
        sk0 = tl.load(
            scale_base.to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0
        )
        sk1 = tl.load(
            (scale_base + 4).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0
        )
        sv0 = tl.load(
            (scale_base + 8).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0
        )
        sv1 = tl.load(
            (scale_base + 12).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0
        )

        k0 = tl.load(
            kv_fp8_ptr + row_offs[None, :] + offs_g[:, None],
            mask=mask_kv[None, :],
            other=0.0,
        ).to(q0.dtype)
        k1 = tl.load(
            kv_fp8_ptr + row_offs[None, :] + (GROUP_SIZE + offs_g)[:, None],
            mask=mask_kv[None, :],
            other=0.0,
        ).to(q0.dtype)
        qk = (tl.dot(q0, k0) * sk0[None, :] + tl.dot(q1, k1) * sk1[None, :]) * (
            sm_scale_log2
        )
        p, re_scale, e_max, e_sum = _online_softmax_update(
            qk, mask_h, mask_kv, e_max, e_sum
        )

        v0 = tl.load(
            kv_fp8_ptr + row_offs[:, None] + (2 * GROUP_SIZE + offs_g)[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        ).to(q0.dtype)
        v1 = tl.load(
            kv_fp8_ptr + row_offs[:, None] + (3 * GROUP_SIZE + offs_g)[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        ).to(q0.dtype)
        acc0 = acc0 * re_scale[:, None] + tl.dot((p * sv0[None, :]).to(q0.dtype), v0)
        acc1 = acc1 * re_scale[:, None] + tl.dot((p * sv1[None, :]).to(q0.dtype), v1)

    return acc0, acc1, e_max, e_sum


@triton.jit(
    do_not_specialize=["seq_kv", "h_q", "index_topk", "sm_scale_log2"],
    do_not_specialize_on_alignment=["topk_length_ptr"],
)
def _sparse_mqa_bf16_final_kernel(
    q_ptr: tl.tensor,
    kv_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    topk_length_ptr: tl.tensor,
    out_ptr: tl.tensor,
    max_logits_ptr: tl.tensor,
    lse_ptr: tl.tensor,
    seq_kv: tl.tensor,
    h_q: tl.tensor,
    index_topk: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    stride_out_token: tl.tensor,
    stride_out_head: tl.tensor,
    stride_lse_token: tl.tensor,
    stride_lse_head: tl.tensor,
    sm_scale_log2: tl.tensor,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    LOGE2_VAL: tl.constexpr,
) -> None:
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head_group = tl.program_id(1)
    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < h_q

    loop_end = index_topk
    if HAS_TOPK_LENGTH:
        loop_end = tl.minimum(tl.load(topk_length_ptr + cur_q), index_topk)

    acc, e_max, e_sum = _compute_bf16_tile(
        q_ptr,
        kv_ptr,
        indices_ptr,
        cur_q,
        cur_head,
        mask_h,
        0,
        loop_end,
        seq_kv,
        stride_q_token,
        stride_q_head,
        stride_kv_token,
        stride_indices_token,
        sm_scale_log2,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        HEAD_DIM=HEAD_DIM,
    )

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)

    offs_d = tl.arange(0, HEAD_DIM)
    out_vals = tl.where(has_valid[:, None], acc / e_sum_safe[:, None], 0.0).to(
        out_ptr.dtype.element_ty
    )
    tl.store(
        out_ptr
        + cur_q * stride_out_token
        + cur_head[:, None] * stride_out_head
        + offs_d[None, :],
        out_vals,
        mask=mask_h[:, None],
    )
    lse = tl.where(
        has_valid,
        (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL,
        float("inf"),
    )
    max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
    lse_off = cur_q * stride_lse_token + cur_head * stride_lse_head
    tl.store(lse_ptr + lse_off, lse, mask=mask_h)
    tl.store(max_logits_ptr + lse_off, max_l, mask=mask_h)


@triton.jit(
    do_not_specialize=["seq_kv", "h_q", "index_topk", "sm_scale_log2"],
    do_not_specialize_on_alignment=["topk_length_ptr"],
)
def _sparse_mqa_bf16_split_kernel(
    q_ptr: tl.tensor,
    kv_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    topk_length_ptr: tl.tensor,
    mid_out_ptr: tl.tensor,
    mid_lse_ptr: tl.tensor,
    mid_max_ptr: tl.tensor,
    seq_kv: tl.tensor,
    h_q: tl.tensor,
    index_topk: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    stride_mid_token: tl.tensor,
    stride_mid_head: tl.tensor,
    stride_mid_split: tl.tensor,
    stride_mlse_token: tl.tensor,
    stride_mlse_head: tl.tensor,
    stride_mlse_split: tl.tensor,
    sm_scale_log2: tl.tensor,
    NUM_KV_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    LOGE2_VAL: tl.constexpr,
) -> None:
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head_group = tl.program_id(1)
    split_id = tl.program_id(2)
    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < h_q

    eff_topk = index_topk
    if HAS_TOPK_LENGTH:
        eff_topk = tl.minimum(tl.load(topk_length_ptr + cur_q), index_topk)
    eff_topk = tl.maximum(eff_topk, 0)

    split_topk = tl.cdiv(eff_topk, NUM_KV_SPLITS)
    split_start = split_id * split_topk
    loop_end = tl.minimum(split_start + split_topk, eff_topk)

    acc, e_max, e_sum = _compute_bf16_tile(
        q_ptr,
        kv_ptr,
        indices_ptr,
        cur_q,
        cur_head,
        mask_h,
        split_start,
        loop_end,
        seq_kv,
        stride_q_token,
        stride_q_head,
        stride_kv_token,
        stride_indices_token,
        sm_scale_log2,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        HEAD_DIM=HEAD_DIM,
    )

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)
    offs_d = tl.arange(0, HEAD_DIM)
    tl.store(
        mid_out_ptr
        + cur_q * stride_mid_token
        + cur_head[:, None] * stride_mid_head
        + split_id * stride_mid_split
        + offs_d[None, :],
        tl.where(has_valid[:, None], acc / e_sum_safe[:, None], 0.0),
        mask=mask_h[:, None],
    )
    mlse_off = (
        cur_q * stride_mlse_token
        + cur_head * stride_mlse_head
        + split_id * stride_mlse_split
    )
    lse = tl.where(has_valid, (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL, -float("inf"))
    max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
    tl.store(mid_lse_ptr + mlse_off, lse, mask=mask_h)
    tl.store(mid_max_ptr + mlse_off, max_l, mask=mask_h)


@triton.jit(
    do_not_specialize=["seq_kv", "h_q", "index_topk", "sm_scale_log2"],
    do_not_specialize_on_alignment=["topk_length_ptr"],
)
def _sparse_mqa_fp8_final_kernel(
    q_ptr: tl.tensor,
    kv_fp8_ptr: tl.tensor,
    kv_u8_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    topk_length_ptr: tl.tensor,
    out_ptr: tl.tensor,
    max_logits_ptr: tl.tensor,
    lse_ptr: tl.tensor,
    seq_kv: tl.tensor,
    h_q: tl.tensor,
    index_topk: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    stride_out_token: tl.tensor,
    stride_out_head: tl.tensor,
    stride_lse_token: tl.tensor,
    stride_lse_head: tl.tensor,
    sm_scale_log2: tl.tensor,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    LOGE2_VAL: tl.constexpr,
) -> None:
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head_group = tl.program_id(1)
    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < h_q

    loop_end = index_topk
    if HAS_TOPK_LENGTH:
        loop_end = tl.minimum(tl.load(topk_length_ptr + cur_q), index_topk)

    acc0, acc1, e_max, e_sum = _compute_fp8_tile(
        q_ptr,
        kv_fp8_ptr,
        kv_u8_ptr,
        indices_ptr,
        cur_q,
        cur_head,
        mask_h,
        0,
        loop_end,
        seq_kv,
        stride_q_token,
        stride_q_head,
        stride_kv_token,
        stride_indices_token,
        sm_scale_log2,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        GROUP_SIZE=GROUP_SIZE,
    )

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)

    offs_g = tl.arange(0, GROUP_SIZE)
    out_base = out_ptr + cur_q * stride_out_token + cur_head[:, None] * stride_out_head
    tl.store(
        out_base + offs_g[None, :],
        tl.where(has_valid[:, None], acc0 / e_sum_safe[:, None], 0.0).to(
            out_ptr.dtype.element_ty
        ),
        mask=mask_h[:, None],
    )
    tl.store(
        out_base + (GROUP_SIZE + offs_g)[None, :],
        tl.where(has_valid[:, None], acc1 / e_sum_safe[:, None], 0.0).to(
            out_ptr.dtype.element_ty
        ),
        mask=mask_h[:, None],
    )
    lse = tl.where(
        has_valid,
        (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL,
        float("inf"),
    )
    max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
    lse_off = cur_q * stride_lse_token + cur_head * stride_lse_head
    tl.store(lse_ptr + lse_off, lse, mask=mask_h)
    tl.store(max_logits_ptr + lse_off, max_l, mask=mask_h)


@triton.jit(
    do_not_specialize=["seq_kv", "h_q", "index_topk", "sm_scale_log2"],
    do_not_specialize_on_alignment=["topk_length_ptr"],
)
def _sparse_mqa_fp8_split_kernel(
    q_ptr: tl.tensor,
    kv_fp8_ptr: tl.tensor,
    kv_u8_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    topk_length_ptr: tl.tensor,
    mid_out_ptr: tl.tensor,
    mid_lse_ptr: tl.tensor,
    mid_max_ptr: tl.tensor,
    seq_kv: tl.tensor,
    h_q: tl.tensor,
    index_topk: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    stride_mid_token: tl.tensor,
    stride_mid_head: tl.tensor,
    stride_mid_split: tl.tensor,
    stride_mlse_token: tl.tensor,
    stride_mlse_head: tl.tensor,
    stride_mlse_split: tl.tensor,
    sm_scale_log2: tl.tensor,
    NUM_KV_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    LOGE2_VAL: tl.constexpr,
) -> None:
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head_group = tl.program_id(1)
    split_id = tl.program_id(2)
    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < h_q

    eff_topk = index_topk
    if HAS_TOPK_LENGTH:
        eff_topk = tl.minimum(tl.load(topk_length_ptr + cur_q), index_topk)
    eff_topk = tl.maximum(eff_topk, 0)

    split_topk = tl.cdiv(eff_topk, NUM_KV_SPLITS)
    split_start = split_id * split_topk
    loop_end = tl.minimum(split_start + split_topk, eff_topk)

    acc0, acc1, e_max, e_sum = _compute_fp8_tile(
        q_ptr,
        kv_fp8_ptr,
        kv_u8_ptr,
        indices_ptr,
        cur_q,
        cur_head,
        mask_h,
        split_start,
        loop_end,
        seq_kv,
        stride_q_token,
        stride_q_head,
        stride_kv_token,
        stride_indices_token,
        sm_scale_log2,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        GROUP_SIZE=GROUP_SIZE,
    )

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)
    offs_g = tl.arange(0, GROUP_SIZE)
    mid_base = (
        mid_out_ptr
        + cur_q * stride_mid_token
        + cur_head[:, None] * stride_mid_head
        + split_id * stride_mid_split
    )
    tl.store(
        mid_base + offs_g[None, :],
        tl.where(has_valid[:, None], acc0 / e_sum_safe[:, None], 0.0),
        mask=mask_h[:, None],
    )
    tl.store(
        mid_base + (GROUP_SIZE + offs_g)[None, :],
        tl.where(has_valid[:, None], acc1 / e_sum_safe[:, None], 0.0),
        mask=mask_h[:, None],
    )
    mlse_off = (
        cur_q * stride_mlse_token
        + cur_head * stride_mlse_head
        + split_id * stride_mlse_split
    )
    lse = tl.where(has_valid, (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL, -float("inf"))
    max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
    tl.store(mid_lse_ptr + mlse_off, lse, mask=mask_h)
    tl.store(mid_max_ptr + mlse_off, max_l, mask=mask_h)


@triton.jit(do_not_specialize=["h_q"])
def _sparse_mqa_merge_kernel(
    mid_out_ptr: tl.tensor,
    mid_lse_ptr: tl.tensor,
    mid_max_ptr: tl.tensor,
    out_ptr: tl.tensor,
    max_logits_ptr: tl.tensor,
    lse_ptr: tl.tensor,
    h_q: tl.tensor,
    stride_mid_token: tl.tensor,
    stride_mid_head: tl.tensor,
    stride_mid_split: tl.tensor,
    stride_mlse_token: tl.tensor,
    stride_mlse_head: tl.tensor,
    stride_mlse_split: tl.tensor,
    stride_out_token: tl.tensor,
    stride_out_head: tl.tensor,
    stride_lse_token: tl.tensor,
    stride_lse_head: tl.tensor,
    NUM_KV_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_DV_TILE: tl.constexpr,
) -> None:
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head_group = tl.program_id(1)
    cur_dv_tile = tl.program_id(2)
    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < h_q
    offs_dv = cur_dv_tile * BLOCK_DV_TILE + tl.arange(0, BLOCK_DV_TILE)

    e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    max_l = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, BLOCK_DV_TILE], dtype=tl.float32)

    mid_base = (
        mid_out_ptr + cur_q * stride_mid_token + cur_head[:, None] * stride_mid_head
    )
    mlse_base = cur_q * stride_mlse_token + cur_head * stride_mlse_head

    for s in tl.static_range(NUM_KV_SPLITS):
        tv = tl.load(
            mid_base + s * stride_mid_split + offs_dv[None, :],
            mask=mask_h[:, None],
            other=0.0,
        )
        tlogic = tl.load(
            mid_lse_ptr + mlse_base + s * stride_mlse_split,
            mask=mask_h,
            other=-float("inf"),
        )
        tmax = tl.load(
            mid_max_ptr + mlse_base + s * stride_mlse_split,
            mask=mask_h,
            other=-float("inf"),
        )
        max_l = tl.maximum(max_l, tmax)
        n_e_max = tl.maximum(tlogic, e_max)
        safe_max = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)
        old_scale = tl.exp(e_max - safe_max)
        exp_logic = tl.exp(tlogic - safe_max)
        acc = acc * old_scale[:, None] + exp_logic[:, None] * tv
        e_sum = e_sum * old_scale + exp_logic
        e_max = n_e_max

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)

    tl.store(
        out_ptr
        + cur_q * stride_out_token
        + cur_head[:, None] * stride_out_head
        + offs_dv[None, :],
        tl.where(has_valid[:, None], acc / e_sum_safe[:, None], 0.0).to(
            out_ptr.dtype.element_ty
        ),
        mask=mask_h[:, None],
    )
    if cur_dv_tile == 0:
        lse = tl.where(
            has_valid,
            e_max + tl.log(e_sum_safe),
            float("inf"),
        )
        lse_off = cur_q * stride_lse_token + cur_head * stride_lse_head
        tl.store(lse_ptr + lse_off, lse, mask=mask_h)
        tl.store(max_logits_ptr + lse_off, max_l, mask=mask_h)


@triton.jit(
    do_not_specialize=["s_kv", "num_rows"],
    do_not_specialize_on_alignment=["rows_ptr"],
)
def _gather_mqa_fp8_rows_kernel(
    kv_fp8_ptr: tl.tensor,
    kv_u8_ptr: tl.tensor,
    kv_row_stride: tl.tensor,
    s_kv: tl.tensor,
    rows_ptr: tl.tensor,
    num_rows: tl.tensor,
    out_ptr: tl.tensor,
    out_row_stride: tl.tensor,
    GROUP_SIZE: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    idx = tl.load(rows_ptr + row)
    valid = (idx >= 0) & (idx < s_kv)
    src_off = idx.to(tl.int64) * kv_row_stride
    dst_base = out_ptr + row * out_row_stride
    cols = tl.arange(0, GROUP_SIZE)
    scale_base = kv_u8_ptr + src_off + 4 * GROUP_SIZE
    for g in tl.static_range(4):
        scale = tl.load(
            (scale_base + g * 4).to(tl.pointer_type(tl.float32)),
            mask=valid,
            other=0.0,
        )
        vals = tl.load(
            kv_fp8_ptr + src_off + g * GROUP_SIZE + cols,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            dst_base + g * GROUP_SIZE + cols,
            (vals * scale).to(tl.bfloat16),
        )


@functools.lru_cache(maxsize=256)
def _choose_num_kv_splits(
    num_tokens: int, num_head_groups: int, index_topk: int, sm_count: int
) -> int:
    baseline = num_tokens * num_head_groups
    if baseline <= 0 or index_topk <= _MIN_TOPK_PER_SPLIT:
        return 1
    max_useful = min(
        triton.next_power_of_2(max(1, index_topk // _MIN_TOPK_PER_SPLIT)),
        max(_KV_SPLITS_CANDIDATES),
    )
    num_splits = 1
    while num_splits < max_useful and (
        baseline * num_splits < sm_count
        or (
            baseline * num_splits < 2 * sm_count
            and index_topk // num_splits > _MIN_TOPK_PER_EXTRA_SPLIT
        )
    ):
        num_splits *= 2
    return num_splits


def _block_h_for(num_heads: int) -> int:
    return min(64, max(16, triton.next_power_of_2(num_heads)))


def _run_sparse_mqa(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None,
    topk_length: torch.Tensor | None,
    out: torch.Tensor | None,
    num_splits: int | None,
    *,
    is_fp8: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert attn_sink is None, (
        f"Triton sparse MQA does not support attn_sink, got {tuple(attn_sink.shape)}"
    )
    assert q.ndim == 3 and kv.ndim == 3 and indices.ndim == 3, (
        f"Expected 3D q, kv, and indices, got shapes {tuple(q.shape)}, "
        f"{tuple(kv.shape)}, and {tuple(indices.shape)}"
    )
    assert q.dtype == torch.bfloat16, f"Expected bfloat16 q, got {q.dtype}"
    s_q, h_q, d = q.shape
    assert d == _HEAD_DIM, f"Expected head dim {_HEAD_DIM}, got {d}"
    assert 1 <= h_q <= _MAX_NUM_HEADS, f"Expected 1..{_MAX_NUM_HEADS} heads, got {h_q}"
    assert kv.shape[1] == 1, f"Expected MQA kv.shape[1] == 1, got {tuple(kv.shape)}"
    assert indices.shape[0] == s_q and indices.shape[1] == 1, (
        f"Expected indices shape ({s_q}, 1, K), got {tuple(indices.shape)}"
    )
    assert q.stride(-1) == 1 and kv.stride(-1) == 1 and indices.stride(-1) == 1, (
        f"Expected contiguous last dim on q, kv, and indices, got strides "
        f"{q.stride()}, {kv.stride()}, and {indices.stride()}"
    )
    if topk_length is not None:
        assert (
            topk_length.ndim == 1
            and topk_length.shape[0] == s_q
            and topk_length.stride(-1) == 1
        ), (
            f"Expected contiguous 1D topk_length of length {s_q}, got shape "
            f"{tuple(topk_length.shape)} and strides {topk_length.stride()}"
        )
    if is_fp8:
        assert kv.dtype == torch.uint8 and kv.shape[2] == FP8_ROW_BYTES, (
            f"Expected uint8 FP8 KV rows of {FP8_ROW_BYTES} bytes, got {kv.dtype} "
            f"{tuple(kv.shape)}"
        )
        assert kv.data_ptr() % 4 == 0 and kv.stride(0) % 4 == 0, (
            f"Expected 4-byte aligned FP8 KV cache and row stride, got "
            f"ptr%4={kv.data_ptr() % 4} and stride(0)={kv.stride(0)}"
        )
    else:
        assert kv.dtype == torch.bfloat16 and kv.shape[2] == 2 * _HEAD_DIM, (
            f"Expected bfloat16 KV rows of width {2 * _HEAD_DIM}, got {kv.dtype} "
            f"{tuple(kv.shape)}"
        )

    if out is None:
        out = torch.empty((s_q, h_q, _HEAD_DIM), dtype=q.dtype, device=q.device)
    else:
        assert out.shape == (s_q, h_q, _HEAD_DIM), (
            f"Expected out shape {(s_q, h_q, _HEAD_DIM)}, got {tuple(out.shape)}"
        )
        assert out.dtype == q.dtype, f"Expected out dtype {q.dtype}, got {out.dtype}"
        assert out.stride(-1) == 1, (
            f"Expected contiguous last dim on out, got strides {out.stride()}"
        )
    max_logits = torch.empty((s_q, h_q), dtype=torch.float32, device=q.device)
    lse = torch.empty((s_q, h_q), dtype=torch.float32, device=q.device)
    if s_q == 0:
        return out, max_logits, lse

    block_h = _block_h_for(h_q)
    num_head_groups = triton.cdiv(h_q, block_h)
    index_topk = indices.shape[2]
    if num_splits is None or num_splits <= 0:
        sm_count = num_compute_units(q.device.index)
        num_splits = _choose_num_kv_splits(s_q, num_head_groups, index_topk, sm_count)
    else:
        num_splits = min(num_splits, max(_KV_SPLITS_CANDIDATES))

    has_topk_length = topk_length is not None
    topk_len_arg = topk_length if topk_length is not None else q
    sm_scale_log2 = float(sm_scale) * LOG2E
    num_warps = 4 if block_h <= 32 else 8

    if num_splits == 1:
        grid = (s_q, num_head_groups)
        if is_fp8:
            _sparse_mqa_fp8_final_kernel[grid](
                q,
                kv.view(torch.float8_e4m3fn),
                kv,
                indices,
                topk_len_arg,
                out,
                max_logits,
                lse,
                kv.shape[0],
                h_q,
                index_topk,
                q.stride(0),
                q.stride(1),
                kv.stride(0),
                indices.stride(0),
                out.stride(0),
                out.stride(1),
                lse.stride(0),
                lse.stride(1),
                sm_scale_log2,
                BLOCK_H=block_h,
                BLOCK_N=_BLOCK_N,
                GROUP_SIZE=_GROUP_SIZE,
                HAS_TOPK_LENGTH=has_topk_length,
                LOGE2_VAL=LOGE2,
                num_warps=num_warps,
                num_stages=2,
            )
        else:
            _sparse_mqa_bf16_final_kernel[grid](
                q,
                kv,
                indices,
                topk_len_arg,
                out,
                max_logits,
                lse,
                kv.shape[0],
                h_q,
                index_topk,
                q.stride(0),
                q.stride(1),
                kv.stride(0),
                indices.stride(0),
                out.stride(0),
                out.stride(1),
                lse.stride(0),
                lse.stride(1),
                sm_scale_log2,
                BLOCK_H=block_h,
                BLOCK_N=_BLOCK_N,
                HEAD_DIM=_HEAD_DIM,
                HAS_TOPK_LENGTH=has_topk_length,
                LOGE2_VAL=LOGE2,
                num_warps=num_warps,
                num_stages=2,
            )
        return out, max_logits, lse

    mid_out = torch.empty(
        (s_q, h_q, num_splits, _HEAD_DIM), dtype=torch.float32, device=q.device
    )
    mid_lse = torch.empty((s_q, h_q, num_splits), dtype=torch.float32, device=q.device)
    mid_max = torch.empty((s_q, h_q, num_splits), dtype=torch.float32, device=q.device)
    split_grid = (s_q, num_head_groups, num_splits)
    if is_fp8:
        _sparse_mqa_fp8_split_kernel[split_grid](
            q,
            kv.view(torch.float8_e4m3fn),
            kv,
            indices,
            topk_len_arg,
            mid_out,
            mid_lse,
            mid_max,
            kv.shape[0],
            h_q,
            index_topk,
            q.stride(0),
            q.stride(1),
            kv.stride(0),
            indices.stride(0),
            mid_out.stride(0),
            mid_out.stride(1),
            mid_out.stride(2),
            mid_lse.stride(0),
            mid_lse.stride(1),
            mid_lse.stride(2),
            sm_scale_log2,
            NUM_KV_SPLITS=num_splits,
            BLOCK_H=block_h,
            BLOCK_N=_BLOCK_N,
            GROUP_SIZE=_GROUP_SIZE,
            HAS_TOPK_LENGTH=has_topk_length,
            LOGE2_VAL=LOGE2,
            num_warps=num_warps,
            num_stages=2,
        )
    else:
        _sparse_mqa_bf16_split_kernel[split_grid](
            q,
            kv,
            indices,
            topk_len_arg,
            mid_out,
            mid_lse,
            mid_max,
            kv.shape[0],
            h_q,
            index_topk,
            q.stride(0),
            q.stride(1),
            kv.stride(0),
            indices.stride(0),
            mid_out.stride(0),
            mid_out.stride(1),
            mid_out.stride(2),
            mid_lse.stride(0),
            mid_lse.stride(1),
            mid_lse.stride(2),
            sm_scale_log2,
            NUM_KV_SPLITS=num_splits,
            BLOCK_H=block_h,
            BLOCK_N=_BLOCK_N,
            HEAD_DIM=_HEAD_DIM,
            HAS_TOPK_LENGTH=has_topk_length,
            LOGE2_VAL=LOGE2,
            num_warps=num_warps,
            num_stages=2,
        )

    num_dv_tiles = _HEAD_DIM // _MERGE_BLOCK_DV
    _sparse_mqa_merge_kernel[(s_q, num_head_groups, num_dv_tiles)](
        mid_out,
        mid_lse,
        mid_max,
        out,
        max_logits,
        lse,
        h_q,
        mid_out.stride(0),
        mid_out.stride(1),
        mid_out.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        mid_lse.stride(2),
        out.stride(0),
        out.stride(1),
        lse.stride(0),
        lse.stride(1),
        NUM_KV_SPLITS=num_splits,
        BLOCK_H=block_h,
        BLOCK_DV_TILE=_MERGE_BLOCK_DV,
        num_warps=4,
    )
    return out, max_logits, lse


def triton_sparse_mqa_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Triton BF16 sparse MQA attention (`[K (256) | V (256)]` rows)."""
    return _run_sparse_mqa(
        q,
        kv,
        indices,
        sm_scale,
        attn_sink,
        topk_length,
        out,
        num_splits,
        is_fp8=False,
    )


def triton_sparse_mqa_fp8_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Triton FP8 (`fp8_ds_mla`) sparse MQA attention (528-byte rows)."""
    return _run_sparse_mqa(
        q,
        kv,
        indices,
        sm_scale,
        attn_sink,
        topk_length,
        out,
        num_splits,
        is_fp8=True,
    )


def triton_sparse_mqa_fp8_gather_bf16(
    kv: torch.Tensor,
    rows: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize selected 528-byte FP8 sparse MQA rows into BF16 `[K | V]`
    rows, writing zeros for row indices outside `[0, kv.shape[0])`."""
    assert kv.ndim == 3 and kv.shape[1] == 1 and kv.shape[2] == FP8_ROW_BYTES, (
        f"Expected kv shape (S_kv, 1, {FP8_ROW_BYTES}), got {tuple(kv.shape)}"
    )
    assert kv.dtype == torch.uint8, f"Expected uint8 FP8 kv cache, got {kv.dtype}"
    assert kv.stride(-1) == 1 and kv.data_ptr() % 4 == 0 and kv.stride(0) % 4 == 0, (
        f"Expected 4-byte aligned FP8 kv with contiguous rows, got "
        f"ptr%4={kv.data_ptr() % 4} and strides {kv.stride()}"
    )
    assert rows.ndim == 1 and rows.dtype == torch.int32 and rows.stride(-1) == 1, (
        f"Expected contiguous 1D int32 rows, got {rows.dtype} shape "
        f"{tuple(rows.shape)} strides {rows.stride()}"
    )
    num_rows = rows.shape[0]
    if out is None:
        out = torch.empty(
            (num_rows, 1, 2 * _HEAD_DIM), dtype=torch.bfloat16, device=kv.device
        )
    else:
        assert out.shape == (num_rows, 1, 2 * _HEAD_DIM), (
            f"Expected out shape {(num_rows, 1, 2 * _HEAD_DIM)}, got {tuple(out.shape)}"
        )
        assert out.dtype == torch.bfloat16, f"Expected bfloat16 out, got {out.dtype}"
        assert out.stride(-1) == 1, (
            f"Expected contiguous last dim on out, got strides {out.stride()}"
        )
    if num_rows == 0:
        return out
    _gather_mqa_fp8_rows_kernel[(num_rows,)](
        kv.view(torch.float8_e4m3fn),
        kv,
        kv.stride(0),
        kv.shape[0],
        rows,
        num_rows,
        out,
        out.stride(0),
        GROUP_SIZE=_GROUP_SIZE,
        num_warps=2,
    )
    return out

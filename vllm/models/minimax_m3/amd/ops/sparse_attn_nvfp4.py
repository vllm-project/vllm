# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton block-sparse GQA attend over ROCm NVFP4 K/V pages (gfx1250).

The `common.ops.sparse_attn` prefill and split-K decode kernels with the K/V
loads replaced by the `nvfp4_triton` page decoders. The fp8 and per-token
scale paths are dropped: NVFP4 K/V carries global scalar scales only. The
split-K merge and the scale-argument checks are reused from `common.ops`.

Prefill normally attends a dequantized bf16 copy (`nvfp4_triton`
`minimax_m3_nvfp4_kv_dequant_pages`) with the bf16 kernel; the in-kernel
prefill here serves graph capture and batches over the dequant budget.
"""

import torch

from vllm.models.minimax_m3.amd.ops.nvfp4_triton import (
    NVFP4_TILE_UNIT,
    nvfp4_k_tile,
    nvfp4_v_tile,
)
from vllm.models.minimax_m3.common.ops.sparse_attn import (
    _KV_SCALE_SCALAR,
    SPARSE_BLOCK_SIZE,
    _kv_scale_args,
    _merge_topk_attn_out_kernel,
)
from vllm.triton_utils import tl, triton

__all__ = ["minimax_m3_sparse_attn_nvfp4", "minimax_m3_sparse_attn_decode_nvfp4"]


def _scalar_kv_scale_args(
    output: torch.Tensor,
    num_kv_heads: int,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    k_arg, v_arg, *_, mode = _kv_scale_args(output, num_kv_heads, k_scale, v_scale)
    if k_scale is not None and mode != _KV_SCALE_SCALAR:
        raise ValueError("NVFP4 K/V supports only scalar k_scale / v_scale")
    return k_arg, v_arg, k_scale is not None


@triton.heuristics(
    {
        "BLOCK_SIZE_D": lambda args: triton.next_power_of_2(args["head_dim"]),
        "BLOCK_SIZE_H": lambda args: triton.next_power_of_2(args["gqa_group_size"]),
        "BLOCK_SIZE_QH": lambda args: (
            args["BLOCK_SIZE_Q"] * triton.next_power_of_2(args["gqa_group_size"])
        ),
    }
)
@triton.jit(do_not_specialize_on_alignment=["seq_lens", "prefix_lens"])
def _gqa_sparse_fwd_nvfp4_kernel(
    q_ptr,  # [total_q, num_heads, head_dim]
    kv_cache_ptr,  # uint8 NVFP4 pages: [num_blocks, 2 * num_kv_heads, ...]
    k_scale_ptr,
    v_scale_ptr,
    t_ptr,  # topk_idx: [num_kv_heads, total_q, topk]
    o_ptr,  # [total_q, num_heads, head_dim]
    block_table_ptr,  # [num_reqs, max_blocks]
    cu_seqlens_q,
    seq_lens,
    prefix_lens,
    num_kv_heads,
    gqa_group_size,
    head_dim,
    max_topk,
    sm_scale,
    stride_qn,
    stride_qh,
    stride_qd,
    stride_kv_blk,
    stride_th,
    stride_tn,
    stride_tk,
    stride_on,
    stride_oh,
    stride_od,
    stride_bt_b,
    BLOCK_SIZE_Q: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,  # == SPARSE_BLOCK_SIZE (128)
    BLOCK_SIZE_D: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    BLOCK_SIZE_QH: tl.constexpr,
    HAS_KV_SCALE: tl.constexpr,  # scalar global K / V scales
):
    sm_scale_log2e = sm_scale * 1.4426950409
    pid_q = tl.program_id(0)
    pid_kh = tl.program_id(1)
    pid_b = tl.program_id(2)
    pid_h = pid_kh * gqa_group_size
    q_start = tl.load(cu_seqlens_q + pid_b)
    q_len = tl.load(cu_seqlens_q + pid_b + 1) - q_start
    seq_len = tl.load(seq_lens + pid_b)
    prefix_len = tl.load(prefix_lens + pid_b)
    if pid_q >= q_len:
        return
    bt_row = block_table_ptr + pid_b * stride_bt_b
    off_n = tl.arange(0, BLOCK_SIZE_K)
    off_d = tl.arange(0, BLOCK_SIZE_D)
    off_h = tl.arange(0, BLOCK_SIZE_H)
    d_mask = off_d < head_dim
    h_mask = off_h < gqa_group_size
    t_ptr_j = t_ptr + (q_start + pid_q) * stride_tn + pid_kh * stride_th
    # Valid block count from seq position (no sentinel): block_size_q == 1.
    q_abs = prefix_len + pid_q * BLOCK_SIZE_Q
    valid_blocks = (q_abs + BLOCK_SIZE_K) // BLOCK_SIZE_K
    real_topk = tl.minimum(max_topk, valid_blocks)
    off_qi = pid_q * BLOCK_SIZE_Q + tl.arange(0, BLOCK_SIZE_Q)
    qo_mask = (
        (off_qi < q_len)[:, None, None] & h_mask[None, :, None] & d_mask[None, None, :]
    )
    q = tl.load(
        q_ptr
        + (q_start + off_qi)[:, None, None] * stride_qn
        + (pid_h + off_h)[None, :, None] * stride_qh
        + off_d[None, None, :] * stride_qd,
        mask=qo_mask,
        other=0.0,
    )
    off_q = (
        tl.arange(0, BLOCK_SIZE_Q)[:, None]
        + pid_q * BLOCK_SIZE_Q
        + prefix_len
        - tl.arange(0, BLOCK_SIZE_K)[None, :]
    )
    k_mul = NVFP4_TILE_UNIT
    v_mul = NVFP4_TILE_UNIT
    if HAS_KV_SCALE:
        k_mul = k_mul * tl.load(k_scale_ptr)
        v_mul = v_mul * tl.load(v_scale_ptr)
    m_i = tl.full((BLOCK_SIZE_QH,), float("-inf"), dtype=tl.float32)
    lse_i = tl.full((BLOCK_SIZE_QH,), float("-inf"), dtype=tl.float32)
    acc_o = tl.zeros((BLOCK_SIZE_QH, BLOCK_SIZE_D), dtype=tl.float32)
    q = tl.reshape(q, BLOCK_SIZE_QH, BLOCK_SIZE_D)
    for _ in range(real_topk):
        blk = tl.load(t_ptr_j).to(tl.int32)
        t_ptr_j = t_ptr_j + stride_tk
        c = blk * BLOCK_SIZE_K
        page_ptr = kv_cache_ptr + tl.load(bt_row + blk).to(tl.int64) * stride_kv_blk
        pos_mask = c + off_n < seq_len
        k = nvfp4_k_tile(page_ptr, pid_kh, num_kv_heads, pos_mask)
        k = (k.to(tl.float32) * k_mul).to(q.dtype)
        qk = tl.zeros((BLOCK_SIZE_Q, BLOCK_SIZE_H, BLOCK_SIZE_K), dtype=tl.float32)
        # causal: q_abs_pos - k_off >= block_start (c)
        qk += tl.where(off_q[:, None, :] >= c, 0, float("-inf"))
        qk = tl.reshape(qk, BLOCK_SIZE_QH, BLOCK_SIZE_K)
        qk += tl.dot(q, k) * sm_scale_log2e
        qk += tl.where(pos_mask[None, :], 0, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        l_ij = tl.sum(p, axis=1)
        acc_o = acc_o * tl.exp2(m_i - m_ij)[:, None]
        v = nvfp4_v_tile(page_ptr, pid_kh, num_kv_heads, pos_mask)
        v = (v.to(tl.float32) * v_mul).to(q.dtype)
        acc_o += tl.dot(p.to(v.dtype), v)
        m_i = m_ij
        lse_i = m_ij + tl.log2(tl.exp2(lse_i - m_ij) + l_ij)
    acc_o = acc_o * tl.exp2(m_i - lse_i)[:, None]
    acc_o = tl.reshape(acc_o, BLOCK_SIZE_Q, BLOCK_SIZE_H, BLOCK_SIZE_D)
    tl.store(
        o_ptr
        + (q_start + off_qi)[:, None, None] * stride_on
        + (pid_h + off_h)[None, :, None] * stride_oh
        + off_d[None, None, :] * stride_od,
        acc_o.to(o_ptr.dtype.element_ty),
        mask=qo_mask,
    )


@triton.heuristics(
    {
        "BLOCK_SIZE_H": lambda args: max(
            16, triton.next_power_of_2(args["gqa_group_size"])
        ),
        "BLOCK_SIZE_D": lambda args: triton.next_power_of_2(args["head_dim"]),
    }
)
@triton.jit(do_not_specialize=["decode_query_len"])
def _gqa_sparse_decode_nvfp4_kernel(
    q_ptr,  # [total_q, num_heads, head_dim]
    kv_cache_ptr,  # uint8 NVFP4 pages: [num_blocks, 2 * num_kv_heads, ...]
    k_scale_ptr,
    v_scale_ptr,
    t_ptr,  # topk_idx: [num_kv_heads, total_q, topk]
    o_ptr,  # partial out: [NUM_TOPK_CHUNKS, total_q, num_heads, head_dim]
    lse_ptr,  # partial lse (log2): [NUM_TOPK_CHUNKS, total_q, num_heads]
    block_table_ptr,  # [num_reqs, max_blocks]
    seq_lens,  # [num_reqs]
    query_start_loc_ptr,  # [num_reqs + 1] int32; read only when VARLEN
    token_to_req_ptr,  # [total_q] int32; read only when VARLEN
    num_reqs,
    total_q,
    num_kv_heads,
    gqa_group_size,
    head_dim,
    max_topk,
    sm_scale,
    decode_query_len,
    stride_qn,
    stride_qh,
    stride_qd,
    stride_kv_blk,
    stride_th,
    stride_tn,
    stride_tk,
    stride_o_c,
    stride_o_b,
    stride_o_h,
    stride_o_d,
    stride_l_c,
    stride_l_b,
    stride_l_h,
    stride_bt_b,
    BLOCK_SIZE_K: tl.constexpr,  # == SPARSE_BLOCK_SIZE (128)
    NUM_TOPK_CHUNKS: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
    HAS_KV_SCALE: tl.constexpr,  # scalar global K / V scales
    VARLEN: tl.constexpr,
):
    # The fp16 tiles are in NVFP4_TILE_UNIT units without the global scale:
    # fold both into the logit scale (and into the output scale below).
    sm_scale_log2e = sm_scale * 1.4426950409 * NVFP4_TILE_UNIT
    out_mul = NVFP4_TILE_UNIT
    if HAS_KV_SCALE:
        sm_scale_log2e = sm_scale_log2e * tl.load(k_scale_ptr)
        out_mul = out_mul * tl.load(v_scale_ptr)
    # split-K over the topk dimension: pid(0) folds (query-token, chunk).
    pid_bc, pid_kh = tl.program_id(0), tl.program_id(1)
    pid_b = pid_bc % total_q
    pid_c = pid_bc // total_q
    if VARLEN:
        req_id = tl.load(token_to_req_ptr + pid_b)
        q_start = tl.load(query_start_loc_ptr + req_id)
        q_len = tl.load(query_start_loc_ptr + req_id + 1) - q_start
        valid_token = pid_b < tl.load(query_start_loc_ptr + num_reqs)
    else:
        req_id = pid_b // decode_query_len
        q_start = req_id * decode_query_len
        q_len = decode_query_len
        valid_token = True
    q_offset = pid_b - q_start
    pid_h = pid_kh * gqa_group_size
    chunk_size_topk = (max_topk + NUM_TOPK_CHUNKS - 1) // NUM_TOPK_CHUNKS
    chunk_start_topk = pid_c * chunk_size_topk
    chunk_end_compiletime = chunk_start_topk + chunk_size_topk

    seq_len = tl.load(seq_lens + req_id)
    query_pos = seq_len - q_len + q_offset
    # Full-CG padding uses zero-length request rows. Clamp to an empty
    # attention range instead of letting padded rows produce negative lengths.
    kv_len = tl.where(valid_token, tl.maximum(query_pos + 1, 0), 0)

    # Upper bound on top-k entries from causal length; entries may be sentinels.
    idx_base = t_ptr + pid_kh * stride_th + pid_b * stride_tn
    num_blocks = (kv_len + BLOCK_SIZE_K - 1) // BLOCK_SIZE_K
    real_topk = tl.minimum(max_topk, num_blocks)
    chunk_end_topk = tl.minimum(chunk_end_compiletime, real_topk)

    off_n = tl.arange(0, BLOCK_SIZE_K)
    off_d = tl.arange(0, BLOCK_SIZE_D)
    off_h = tl.arange(0, BLOCK_SIZE_H)
    d_mask = off_d < head_dim
    h_mask = off_h < gqa_group_size
    hd_mask = h_mask[:, None] & d_mask[None, :]
    bt_row = block_table_ptr + req_id * stride_bt_b

    m_i = tl.full((BLOCK_SIZE_H,), float("-inf"), dtype=tl.float32)
    lse_i = tl.full((BLOCK_SIZE_H,), float("-inf"), dtype=tl.float32)
    acc_o = tl.zeros((BLOCK_SIZE_H, BLOCK_SIZE_D), dtype=tl.float32)
    q = tl.load(
        q_ptr
        + pid_b * stride_qn
        + (pid_h + off_h)[:, None] * stride_qh
        + off_d[None, :] * stride_qd,
        mask=hd_mask,
        other=0.0,
    ).to(tl.float16)  # fp16 dots against the fp16 NVFP4 tiles

    cur_idx_ptr = idx_base + chunk_start_topk * stride_tk
    for _ in tl.range(chunk_start_topk, chunk_end_topk):
        blk = tl.load(cur_idx_ptr).to(tl.int32)
        cur_idx_ptr = cur_idx_ptr + stride_tk
        # topk_idx uses -1 for unused entries. Select a safe logical block
        # before dereferencing the block table; invalid and future blocks then
        # contribute a neutral online-softmax update without control flow.
        valid_blk = (blk >= 0) & (blk < num_blocks)
        safe_blk = tl.where(valid_blk, blk, 0)
        c = safe_blk * BLOCK_SIZE_K
        page_ptr = (
            kv_cache_ptr + tl.load(bt_row + safe_blk).to(tl.int64) * stride_kv_blk
        )
        pos_mask = (c + off_n < kv_len) & valid_blk
        k = nvfp4_k_tile(page_ptr, pid_kh, num_kv_heads, pos_mask)
        qk = tl.zeros((BLOCK_SIZE_H, BLOCK_SIZE_K), dtype=tl.float32)
        qk += tl.where(pos_mask[None, :], 0, float("-inf"))
        qk += tl.dot(q, k) * sm_scale_log2e
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(valid_blk, m_ij, 0.0)
        p = tl.where(pos_mask[None, :], tl.exp2(qk - m_safe[:, None]), 0.0)
        l_ij = tl.sum(p, axis=1)
        alpha = tl.where(valid_blk, tl.exp2(m_i - m_safe), 1.0)
        acc_o = acc_o * alpha[:, None]
        v = nvfp4_v_tile(page_ptr, pid_kh, num_kv_heads, pos_mask)
        acc_o += tl.dot(p.to(v.dtype), v)
        lse_ij = m_safe + tl.log2(tl.exp2(lse_i - m_safe) + l_ij)
        m_i = tl.where(valid_blk, m_safe, m_i)
        lse_i = tl.where(valid_blk, lse_ij, lse_i)

    # Empty chunks for active rows must store zero output; otherwise the merge
    # can hit 0 * NaN. All-empty padded rows may still produce NaNs in merge.
    scale = tl.where(lse_i > float("-inf"), tl.exp2(m_i - lse_i), tl.zeros_like(lse_i))
    acc_o = acc_o * (scale * out_mul)[:, None]
    tl.store(
        o_ptr
        + pid_c * stride_o_c
        + pid_b * stride_o_b
        + (pid_h + off_h)[:, None] * stride_o_h
        + off_d[None, :] * stride_o_d,
        acc_o.to(o_ptr.dtype.element_ty),
        mask=hd_mask,
    )
    tl.store(
        lse_ptr
        + pid_c * stride_l_c
        + pid_b * stride_l_b
        + (pid_h + off_h) * stride_l_h,
        lse_i.to(lse_ptr.dtype.element_ty),
        mask=h_mask,
    )


@torch.no_grad()
def minimax_m3_sparse_attn_nvfp4(
    q: torch.Tensor,  # [total_q, num_heads, head_dim]
    kv_cache: torch.Tensor,  # uint8 NVFP4 pages
    topk_idx: torch.Tensor,  # [num_kv_heads, total_q, topk]
    block_table: torch.Tensor,  # [batch, max_blocks]
    cu_seqlens_q: torch.Tensor,  # [batch+1] int32
    seq_lens: torch.Tensor,  # [batch] int32
    prefix_lens: torch.Tensor,  # [batch] int32
    max_query_len: int,
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor,  # [total_q, num_heads, head_dim]
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> None:
    """`minimax_m3_sparse_attn` over NVFP4 pages, decoded in the kernel."""
    # Each KV head stores K and V as two page slots.
    assert kv_cache.dtype == torch.uint8 and kv_cache.shape[1] == 2 * num_kv_heads
    total_q, num_heads, head_dim = q.shape
    batch = cu_seqlens_q.shape[0] - 1
    k_arg, v_arg, has_scale = _scalar_kv_scale_args(
        output, num_kv_heads, k_scale, v_scale
    )
    grid = (max_query_len, num_kv_heads, batch)
    _gqa_sparse_fwd_nvfp4_kernel[grid](
        q,
        kv_cache,
        k_arg,
        v_arg,
        topk_idx,
        output,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        num_kv_heads,
        num_heads // num_kv_heads,
        head_dim,
        topk_idx.shape[-1],
        sm_scale,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        kv_cache.stride(0),
        topk_idx.stride(0),
        topk_idx.stride(1),
        topk_idx.stride(2),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        block_table.stride(0),
        BLOCK_SIZE_Q=1,
        BLOCK_SIZE_K=SPARSE_BLOCK_SIZE,
        HAS_KV_SCALE=has_scale,
    )


@torch.no_grad()
def minimax_m3_sparse_attn_decode_nvfp4(
    q: torch.Tensor,  # [total_q, num_heads, head_dim]
    kv_cache: torch.Tensor,  # uint8 NVFP4 pages
    topk_idx: torch.Tensor,  # [num_kv_heads, total_q, topk]
    block_table: torch.Tensor,  # [num_reqs, max_blocks]
    seq_lens: torch.Tensor,  # [num_reqs] int32
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor,  # [total_q, num_heads, head_dim]
    decode_query_len: int,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    token_to_req_indices: torch.Tensor | None = None,
) -> None:
    """`minimax_m3_sparse_attn_decode` over NVFP4 pages, decoded in the kernel."""
    # Each KV head stores K and V as two page slots.
    assert kv_cache.dtype == torch.uint8 and kv_cache.shape[1] == 2 * num_kv_heads
    total_q, num_heads, head_dim = q.shape
    varlen = query_start_loc is not None
    if query_start_loc is not None:
        assert token_to_req_indices is not None
        assert query_start_loc.shape[0] == seq_lens.shape[0] + 1
        assert token_to_req_indices.shape[0] >= total_q
    else:
        assert total_q == seq_lens.shape[0] * decode_query_len
    # Triton requires pointer arguments even when the constexpr branch
    # does not read them.
    qsl_arg = query_start_loc if query_start_loc is not None else seq_lens
    t2r_arg = token_to_req_indices if token_to_req_indices is not None else seq_lens
    max_topk = topk_idx.shape[-1]
    k_arg, v_arg, has_scale = _scalar_kv_scale_args(
        output, num_kv_heads, k_scale, v_scale
    )
    # split-K over the selected blocks; chunk count is shape-constant (cuda graph).
    TARGET_GRID = 256
    target = max(1, min(max_topk, TARGET_GRID // max(1, total_q * num_kv_heads)))
    num_topk_chunks = 1 << (target.bit_length() - 1)
    o_partial = torch.empty(
        num_topk_chunks, total_q, num_heads, head_dim, dtype=q.dtype, device=q.device
    )
    lse_partial = torch.empty(
        num_topk_chunks, total_q, num_heads, dtype=torch.float32, device=q.device
    )
    grid = (total_q * num_topk_chunks, num_kv_heads)
    _gqa_sparse_decode_nvfp4_kernel[grid](
        q,
        kv_cache,
        k_arg,
        v_arg,
        topk_idx,
        o_partial,
        lse_partial,
        block_table,
        seq_lens,
        qsl_arg,
        t2r_arg,
        seq_lens.shape[0],
        total_q,
        num_kv_heads,
        num_heads // num_kv_heads,
        head_dim,
        max_topk,
        sm_scale,
        decode_query_len,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        kv_cache.stride(0),
        topk_idx.stride(0),
        topk_idx.stride(1),
        topk_idx.stride(2),
        o_partial.stride(0),
        o_partial.stride(1),
        o_partial.stride(2),
        o_partial.stride(3),
        lse_partial.stride(0),
        lse_partial.stride(1),
        lse_partial.stride(2),
        block_table.stride(0),
        BLOCK_SIZE_K=SPARSE_BLOCK_SIZE,
        NUM_TOPK_CHUNKS=num_topk_chunks,
        HAS_KV_SCALE=has_scale,
        VARLEN=varlen,
        # The tile decode spills at the default 4 warps (2x slower at 64 reqs).
        num_warps=8,
    )
    _merge_topk_attn_out_kernel[(total_q, num_heads)](
        o_partial,
        lse_partial,
        output,
        head_dim,
        o_partial.stride(0),
        o_partial.stride(1),
        o_partial.stride(2),
        o_partial.stride(3),
        lse_partial.stride(0),
        lse_partial.stride(1),
        lse_partial.stride(2),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        NUM_TOPK_CHUNKS=num_topk_chunks,
        USE_PDL=False,
    )

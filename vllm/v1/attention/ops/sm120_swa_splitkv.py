# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 GQA-Packed Deterministic Split-KV Sliding-Window & Verify Attention.

In FlashAttention-2 (`flash::mha_varlen_fwd`), both GQA query-head packing and
`flash::set_params_splitkv` are gated on:
    `seqlenq_ngroups_swapped = (max_seqlen_q == 1) && (num_heads > num_heads_k)`
                            `&& (window_size_left < 0 && window_size_right < 0)`
                            `&& (p_dropout == 0.f) && (head_size % 8 == 0)`
                            `&& !alibi_slopes.has_value();`

On SM12x GPUs (which select FA2 for `head_dim=128`), any sliding-window layer
(`window_size_left >= 0`, causal or symmetric non-causal draft) or multi-token
speculative verification step (`max_seqlen_q > 1`) sets
`seqlenq_ngroups_swapped = false`, disabling GQA head packing (`G`-fold
redundant KV reads) and bypassing `set_params_splitkv` (`num_splits = 1`).

This module provides a deterministic two-stage Triton Split-KV kernel for SM12x:
  - Packs `G` GQA query heads and up to `8` query tokens into `BLOCK_M = 128`
    (`num_warps = 8`, `warpsPerCTA = [8, 1]`, `0` register spills, `<= 64 KiB`
    SMEM <= `99 KiB` SM120 limit) for single-pass (`1x` at `q_len <= 8`, `2x`
    at `q_len <= 16`) HBM KV reads.
  - Uses uniform scalar `block_table` loads (`SINGLE_PAGE`) whenever
    `PAGE_SIZE >= BLOCK_N` and `PAGE_SIZE % BLOCK_N == 0` (e.g. `64`, `256`).
  - Supports both causal (`CAUSAL=True`, SWA or global verify) and symmetric
    non-causal SWA (`CAUSAL=False`, `(-WINDOW < dist < WINDOW)`, e.g. DFlash-2
    parallel block-diffusion draft layers).
  - Zero unordered floating-point atomics: Stage 1 writes per-split FP32
    `(OutPart, LsePart)` into a capture-safe `32.25 MiB` static workspace and
    Stage 2 reduces splits in strict ascending `0 .. num_splits - 1` order.
  - Under `VLLM_BATCH_INVARIANT=1`, locks `(BLOCK_M=max(16, G), BLOCK_N=32,
    num_splits=1)` for bitwise batch-size invariance.
"""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton

_LOG2E: float = 1.4426950408889634
_SM120_DEFAULT_SMS: int = 188
_DEVICE_NUM_SMS: dict[int, int] = {}
_MAX_WORKSPACE_ROWS: int = 2048  # 32.25 MiB static per-device workspace
_MAX_WORKSPACE_HEADS: int = 32
_HEAD_DIM_SUPPORTED: int = 128

# Fixed-address per-device workspace: (out_part_flat, lse_part_flat).
# Allocated outside stream capture and reused across all CUDAGraph replays.
_STATIC_WORKSPACE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_device_num_sms(device: torch.device) -> int:
    dev_idx = (
        device.index if device.index is not None else torch.cuda.current_device()
    )
    sms = _DEVICE_NUM_SMS.get(dev_idx)
    if sms is None:
        sms = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
        _DEVICE_NUM_SMS[dev_idx] = sms
    return sms


def _get_workspace(
    device: torch.device,
    num_splits: int,
    num_tokens: int,
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    needed_rows = num_splits * num_tokens
    dev_idx = (
        device.index if device.index is not None else torch.cuda.current_device()
    )
    if (
        needed_rows <= _MAX_WORKSPACE_ROWS
        and num_heads <= _MAX_WORKSPACE_HEADS
        and head_dim == _HEAD_DIM_SUPPORTED
    ):
        ws = _STATIC_WORKSPACE.get(dev_idx)
        if ws is None and not torch.cuda.is_current_stream_capturing():
            out_buf = torch.empty(
                (_MAX_WORKSPACE_ROWS, _MAX_WORKSPACE_HEADS, _HEAD_DIM_SUPPORTED),
                dtype=torch.float32,
                device=device,
            )
            lse_buf = torch.empty(
                (_MAX_WORKSPACE_ROWS, _MAX_WORKSPACE_HEADS),
                dtype=torch.float32,
                device=device,
            )
            ws = (out_buf, lse_buf)
            _STATIC_WORKSPACE[dev_idx] = ws
        if ws is not None:
            out_flat, lse_flat = ws
            out_part = out_flat[:needed_rows].view(
                num_splits, num_tokens, _MAX_WORKSPACE_HEADS, _HEAD_DIM_SUPPORTED
            )
            lse_part = lse_flat[:needed_rows].view(
                num_splits, num_tokens, _MAX_WORKSPACE_HEADS
            )
            return out_part, lse_part

    out_part = torch.empty(
        (num_splits, num_tokens, num_heads, head_dim),
        dtype=torch.float32,
        device=device,
    )
    lse_part = torch.empty(
        (num_splits, num_tokens, num_heads),
        dtype=torch.float32,
        device=device,
    )
    return out_part, lse_part


@triton.jit
def _sm120_swa_gqa_splitkv_partial_kernel(
    Q_ptr,
    K_cache_ptr,
    V_cache_ptr,
    block_table_ptr,
    cu_seqlens_q_ptr,
    seqused_k_ptr,
    Out_ptr,
    OutPart_ptr,
    LsePart_ptr,
    sm_scale_log2,
    stride_qt,
    stride_qh,
    stride_kb,
    stride_kn,
    stride_kh,
    stride_bt_req,
    stride_ot,
    stride_oh,
    stride_ps,
    stride_pt,
    stride_ph,
    stride_ls,
    stride_lt,
    num_splits,
    CAUSAL: tl.constexpr,
    WINDOW: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    G: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SINGLE_SPLIT: tl.constexpr,
):
    TOKENS_PER_TILE: tl.constexpr = BLOCK_M // G

    pid0 = tl.program_id(0)
    split_id = tl.program_id(1)
    req_id = tl.program_id(2)

    kv_head = pid0 % NUM_KV_HEADS
    m_tile = pid0 // NUM_KV_HEADS

    q_start = tl.load(cu_seqlens_q_ptr + req_id)
    q_end = tl.load(cu_seqlens_q_ptr + req_id + 1)
    q_len = q_end - q_start
    t0 = m_tile * TOKENS_PER_TILE
    if t0 >= q_len:
        return

    stride_qt = tl.multiple_of(stride_qt, HEAD_DIM)
    stride_qh = tl.multiple_of(stride_qh, HEAD_DIM)
    stride_kb = tl.multiple_of(stride_kb, HEAD_DIM)
    stride_kn = tl.multiple_of(stride_kn, HEAD_DIM)
    stride_kh = tl.multiple_of(stride_kh, HEAD_DIM)
    stride_ot = tl.multiple_of(stride_ot, HEAD_DIM)
    stride_oh = tl.multiple_of(stride_oh, HEAD_DIM)
    stride_pt = tl.multiple_of(stride_pt, HEAD_DIM)
    stride_ph = tl.multiple_of(stride_ph, HEAD_DIM)

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.max_contiguous(
        tl.multiple_of(tl.arange(0, HEAD_DIM), HEAD_DIM), HEAD_DIM
    )
    offs_n = tl.arange(0, BLOCK_N)

    tok_in_tile = offs_m // G
    gqa_idx = offs_m % G
    local_t = t0 + tok_in_tile
    row_valid = local_t < q_len
    global_tok = (q_start + local_t).to(tl.int64)
    q_head = kv_head * G + gqa_idx

    seqlen_k = tl.load(seqused_k_ptr + req_id)
    pos_q = (seqlen_k - q_len) + local_t

    t_hi = tl.minimum(q_len, t0 + TOKENS_PER_TILE) - 1
    pos_lo = (seqlen_k - q_len) + t0
    pos_hi = (seqlen_k - q_len) + t_hi

    if WINDOW > 0:
        k_min = tl.maximum(0, pos_lo - (WINDOW - 1))
    else:
        k_min = 0

    if CAUSAL:
        k_end = tl.minimum(seqlen_k, tl.maximum(0, pos_hi + 1))
    elif WINDOW > 0:
        k_end = tl.minimum(seqlen_k, tl.maximum(0, pos_hi + WINDOW))
    else:
        k_end = seqlen_k

    n_lo = k_min // BLOCK_N
    n_hi = tl.where(k_end > k_min, (k_end + BLOCK_N - 1) // BLOCK_N, n_lo)

    if n_lo + split_id >= n_hi:
        if SINGLE_SPLIT:
            out_ptrs = (
                Out_ptr
                + global_tok[:, None] * stride_ot
                + q_head[:, None] * stride_oh
                + offs_d[None, :]
            )
            tl.store(
                out_ptrs,
                tl.zeros([BLOCK_M, HEAD_DIM], dtype=Out_ptr.dtype.element_ty),
                mask=row_valid[:, None],
            )
        else:
            lse_ptrs = (
                LsePart_ptr
                + split_id * stride_ls
                + global_tok * stride_lt
                + q_head
            )
            tl.store(
                lse_ptrs,
                tl.full([BLOCK_M], -float("inf"), dtype=tl.float32),
                mask=row_valid,
            )
        return

    q_ptrs = (
        Q_ptr
        + global_tok[:, None] * stride_qt
        + q_head[:, None] * stride_qh
        + offs_d[None, :]
    )
    q = tl.load(q_ptrs, mask=row_valid[:, None], other=0.0)

    bt_req_ptr = block_table_ptr + req_id.to(tl.int64) * stride_bt_req
    kh_off = kv_head.to(tl.int64) * stride_kh

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    SINGLE_PAGE: tl.constexpr = (PAGE_SIZE >= BLOCK_N) and (
        PAGE_SIZE % BLOCK_N == 0
    )
    step = 1 if SINGLE_SPLIT else num_splits

    for n in range(n_lo + split_id, n_hi, step):
        keys = n * BLOCK_N + offs_n
        key_valid = keys < seqlen_k
        if SINGLE_PAGE:
            tile_start = n * BLOCK_N
            page_idx = tile_start // PAGE_SIZE
            phys_page = tl.load(
                bt_req_ptr + page_idx, mask=tile_start < seqlen_k, other=0
            ).to(tl.int64)
            page_off = ((tile_start % PAGE_SIZE) + offs_n).to(tl.int64)
        else:
            page_idx = keys // PAGE_SIZE
            page_off = (keys % PAGE_SIZE).to(tl.int64)
            phys_page = tl.load(
                bt_req_ptr + page_idx, mask=key_valid, other=0
            ).to(tl.int64)

        kv_rows = tl.multiple_of(
            phys_page * stride_kb + page_off * stride_kn + kh_off, HEAD_DIM
        )
        k = tl.load(
            K_cache_ptr + kv_rows[:, None] + offs_d[None, :],
            mask=key_valid[:, None],
            other=0.0,
        )

        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
        dist = pos_q[:, None] - keys[None, :]
        if CAUSAL:
            if WINDOW > 0:
                vis = (
                    row_valid[:, None]
                    & key_valid[None, :]
                    & (dist >= 0)
                    & (dist < WINDOW)
                )
            else:
                vis = row_valid[:, None] & key_valid[None, :] & (dist >= 0)
        else:
            if WINDOW > 0:
                vis = (
                    row_valid[:, None]
                    & key_valid[None, :]
                    & (dist > -WINDOW)
                    & (dist < WINDOW)
                )
            else:
                vis = row_valid[:, None] & key_valid[None, :]
        qk = tl.where(vis, qk, -float("inf"))

        row_max = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, row_max)
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.math.exp2(
            tl.where(m_i == -float("inf"), -float("inf"), m_i - m_safe)
        )
        p = tl.math.exp2(qk - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v = tl.load(
            V_cache_ptr + kv_rows[:, None] + offs_d[None, :],
            mask=key_valid[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v)
        m_i = m_new

    has_any = l_i > 0.0
    inv_l = tl.where(has_any, 1.0 / l_i, 0.0)
    out_tile = acc * inv_l[:, None]

    if SINGLE_SPLIT:
        out_ptrs = (
            Out_ptr
            + global_tok[:, None] * stride_ot
            + q_head[:, None] * stride_oh
            + offs_d[None, :]
        )
        tl.store(
            out_ptrs,
            out_tile.to(Out_ptr.dtype.element_ty),
            mask=row_valid[:, None],
        )
    else:
        lse = tl.where(has_any, m_i + tl.math.log2(l_i), -float("inf"))
        part_ptrs = (
            OutPart_ptr
            + split_id * stride_ps
            + global_tok[:, None] * stride_pt
            + q_head[:, None] * stride_ph
            + offs_d[None, :]
        )
        lse_ptrs = (
            LsePart_ptr
            + split_id * stride_ls
            + global_tok * stride_lt
            + q_head
        )
        tl.store(part_ptrs, out_tile, mask=row_valid[:, None])
        tl.store(lse_ptrs, lse, mask=row_valid)


@triton.jit
def _sm120_swa_gqa_splitkv_combine_kernel(
    OutPart_ptr,
    LsePart_ptr,
    Out_ptr,
    stride_ps,
    stride_pt,
    stride_ph,
    stride_ls,
    stride_lt,
    stride_ot,
    stride_oh,
    num_splits,
    HEAD_DIM: tl.constexpr,
):
    tok_id = tl.program_id(0).to(tl.int64)
    head_id = tl.program_id(1).to(tl.int64)
    offs_d = tl.arange(0, HEAD_DIM)

    base_lse = tok_id * stride_lt + head_id
    base_part = tok_id * stride_pt + head_id * stride_ph

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    for s in range(0, num_splits):
        lse_s = tl.load(LsePart_ptr + s * stride_ls + base_lse)
        if lse_s > -float("inf"):
            part_s = tl.load(OutPart_ptr + s * stride_ps + base_part + offs_d)
            m_new = tl.maximum(m_i, lse_s)
            alpha = tl.where(
                m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_new)
            )
            beta = tl.math.exp2(lse_s - m_new)
            l_i = l_i * alpha + beta
            acc = acc * alpha + part_s * beta
            m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out = (acc * inv_l).to(Out_ptr.dtype.element_ty)
    tl.store(Out_ptr + tok_id * stride_ot + head_id * stride_oh + offs_d, out)


def plan_sm120_swa_splitkv(
    *,
    num_reqs: int,
    num_actual_tokens: int,
    max_seqlen_q: int,
    num_heads: int,
    num_kv_heads: int,
    window: int,
    batch_invariant: bool = False,
    num_sms: int = _SM120_DEFAULT_SMS,
) -> tuple[int, int, int]:
    """Return `(block_m, block_n, num_splits)` deterministically from static shapes."""
    g = num_heads // num_kv_heads
    if batch_invariant:
        return max(16, g), 32, 1

    q_rows = max_seqlen_q * g
    if q_rows <= 16:
        block_m = 16
    elif q_rows <= 32 or g < 8 or (window > 0 and num_reqs <= 2):
        block_m = 32
    else:
        block_m = 128

    block_n = 32
    tokens_per_tile = block_m // g
    m_tiles_per_req = (max_seqlen_q + tokens_per_tile - 1) // tokens_per_tile
    base_ctas = max(1, m_tiles_per_req * num_reqs * num_kv_heads)

    if block_m >= 128:
        s1 = max(1, num_sms // base_ctas)
        target_ctas = (
            num_sms
            if (s1 * base_ctas >= int(0.80 * num_sms))
            else (2 * num_sms)
        )
        if window > 0:
            max_window_tiles = (window + max_seqlen_q + block_n - 1) // block_n
            max_window_splits = max(1, (max_window_tiles + 3) // 4)
            raw_splits = min(
                max_window_splits, max(1, target_ctas // base_ctas)
            )
        else:
            raw_splits = min(96, max(1, target_ctas // base_ctas))
    else:
        target_ctas = 2 * num_sms
        if window > 0:
            max_window_tiles = (window + max_seqlen_q + block_n - 1) // block_n
            max_window_splits = max(1, (max_window_tiles + 1) // 2)
            raw_splits = min(
                32, max_window_splits, max(1, target_ctas // base_ctas)
            )
        else:
            raw_splits = min(64, max(1, target_ctas // base_ctas))

    if num_actual_tokens > 0:
        max_ws_splits = max(1, _MAX_WORKSPACE_ROWS // num_actual_tokens)
        raw_splits = min(raw_splits, max_ws_splits)

    return block_m, block_n, max(1, raw_splits)


def sm120_swa_gqa_splitkv_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    block_table: torch.Tensor,
    *,
    max_seqlen_q: int,
    softmax_scale: float,
    window_left: int,
    causal: bool = True,
    batch_invariant: bool = False,
) -> torch.Tensor:
    """Execute SM120 GQA-packed deterministic Split-KV paged attention into `out`."""
    num_actual_tokens, num_heads, head_dim = q.shape
    if num_actual_tokens == 0:
        return out

    num_kv_heads = k_cache.shape[2]
    page_size = k_cache.shape[1]
    g = num_heads // num_kv_heads
    num_reqs = cu_seqlens_q.shape[0] - 1
    window = (window_left + 1) if window_left >= 0 else 0

    block_m, block_n, num_splits = plan_sm120_swa_splitkv(
        num_reqs=num_reqs,
        num_actual_tokens=num_actual_tokens,
        max_seqlen_q=max_seqlen_q,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        window=window,
        batch_invariant=batch_invariant,
        num_sms=_get_device_num_sms(q.device),
    )

    tokens_per_tile = block_m // g
    num_m_tiles_per_req = (max_seqlen_q + tokens_per_tile - 1) // tokens_per_tile
    single_split = num_splits == 1

    if not single_split:
        out_part, lse_part = _get_workspace(
            q.device, num_splits, num_actual_tokens, num_heads, head_dim
        )
        stride_ps, stride_pt, stride_ph = (
            out_part.stride(0),
            out_part.stride(1),
            out_part.stride(2),
        )
        stride_ls, stride_lt = lse_part.stride(0), lse_part.stride(1)
    else:
        out_part = out
        lse_part = out
        stride_ps = stride_pt = stride_ph = 0
        stride_ls = stride_lt = 0

    grid_partial = (num_m_tiles_per_req * num_kv_heads, num_splits, num_reqs)
    _sm120_swa_gqa_splitkv_partial_kernel[grid_partial](
        q,
        k_cache,
        v_cache,
        block_table,
        cu_seqlens_q,
        seqused_k,
        out,
        out_part,
        lse_part,
        float(softmax_scale * _LOG2E),
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        stride_ps,
        stride_pt,
        stride_ph,
        stride_ls,
        stride_lt,
        num_splits,
        CAUSAL=bool(causal),
        WINDOW=window,
        NUM_KV_HEADS=num_kv_heads,
        G=g,
        HEAD_DIM=head_dim,
        PAGE_SIZE=page_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        SINGLE_SPLIT=single_split,
        num_warps=8 if (block_m >= 64 or block_n >= 64) else 4,
        num_stages=2,
    )

    if not single_split:
        grid_combine = (num_actual_tokens, num_heads)
        _sm120_swa_gqa_splitkv_combine_kernel[grid_combine](
            out_part,
            lse_part,
            out,
            stride_ps,
            stride_pt,
            stride_ph,
            stride_ls,
            stride_lt,
            out.stride(0),
            out.stride(1),
            num_splits,
            HEAD_DIM=head_dim,
            num_warps=4,
            num_stages=1,
        )

    return out

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused Triton kernels for dual-clock compaction, KV metadata, and norms."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _age_priority_compact_kernel(
    active_slots_ptr,
    num_active,
    stalled_pool_ptr,
    wait_age_pool_ptr,
    chunk_lens_pool_ptr,
    src_btable_ptr,
    src_btable_stride,
    out_glob_slots_ptr,
    out_glob_pos_ptr,
    out_glob_seqlens_ptr,
    out_glob_slot_map_ptr,
    out_due_count_ptr,
    block_size,
    EVENT_CAP: tl.constexpr,
    BLOCK_B: tl.constexpr,
    USE_AGE_PRIORITY: tl.constexpr = True,
):
    offs = tl.arange(0, BLOCK_B)
    in_range = offs < num_active
    slot = tl.load(active_slots_ptr + offs, mask=in_range, other=-1).to(tl.int32)
    valid = in_range & (slot >= 0)

    safe_slot = tl.maximum(slot, 0)
    is_due = valid & (
        tl.load(stalled_pool_ptr + safe_slot, mask=valid, other=False).to(tl.int32) != 0
    )
    age = tl.load(wait_age_pool_ptr + safe_slot, mask=is_due, other=0).to(tl.int32)

    u_total = tl.sum(is_due.to(tl.int32), axis=0)
    tl.store(out_due_count_ptr, u_total)

    age_key = ((524287 - tl.minimum(age, 524287)) << 12) if USE_AGE_PRIORITY else 0
    key = tl.where(is_due, age_key | offs, 2147483647)
    rank = tl.sum((key[None, :] < key[:, None]).to(tl.int32), axis=1)

    u_sel = tl.minimum(u_total, EVENT_CAP)
    selected = is_due & (rank < EVENT_CAP)
    overflow = is_due & (rank >= EVENT_CAP)

    # Disjoint index ranges `[0, u_sel)` (selected) vs. `[u_sel, EVENT_CAP)` (padded)
    # eliminate all cross-warp global write-after-write races without any barrier.
    cap_offs = tl.arange(0, BLOCK_B)
    pad_mask = (cap_offs >= u_sel) & (cap_offs < EVENT_CAP)
    tl.store(out_glob_slots_ptr + cap_offs, -1, mask=pad_mask)
    tl.store(out_glob_pos_ptr + cap_offs, 0, mask=pad_mask)
    tl.store(out_glob_seqlens_ptr + cap_offs, 0, mask=pad_mask)
    tl.store(out_glob_slot_map_ptr + cap_offs, -1, mask=pad_mask)

    tl.store(stalled_pool_ptr + safe_slot, False, mask=selected)
    tl.store(wait_age_pool_ptr + safe_slot, 0, mask=selected)
    tl.store(wait_age_pool_ptr + safe_slot, age + 1, mask=overflow)

    old_chunk_len = tl.load(chunk_lens_pool_ptr + safe_slot, mask=selected, other=0).to(
        tl.int32
    )
    new_chunk_len = old_chunk_len + 1
    tl.store(chunk_lens_pool_ptr + safe_slot, new_chunk_len, mask=selected)

    blk_col = old_chunk_len // block_size
    blk_off = old_chunk_len % block_size
    phys_blk = tl.load(
        src_btable_ptr + safe_slot * src_btable_stride + blk_col,
        mask=selected,
        other=0,
    ).to(tl.int64)
    phys_slot = phys_blk * block_size + blk_off

    tl.store(out_glob_slots_ptr + rank, slot, mask=selected)
    tl.store(out_glob_pos_ptr + rank, old_chunk_len, mask=selected)
    tl.store(out_glob_seqlens_ptr + rank, new_chunk_len, mask=selected)
    tl.store(out_glob_slot_map_ptr + rank, phys_slot, mask=selected)


@triton.jit
def _gather_compact_btable_kernel(
    glob_slots_ptr,
    glob_seqlens_ptr,
    src_btable_ptr,
    src_btable_stride,
    dst_btable_ptr,
    dst_btable_stride,
    max_blocks,
    block_size,
    BLOCK_BT: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    slot = tl.load(glob_slots_ptr + row).to(tl.int64)
    if slot < 0:
        if tile == 0:
            tl.store(dst_btable_ptr + row * dst_btable_stride, 0)
        return
    seq_len = tl.load(glob_seqlens_ptr + row)
    n_live_blks = (seq_len + block_size - 1) // block_size
    if tile * BLOCK_BT >= n_live_blks:
        return
    cols = tile * BLOCK_BT + tl.arange(0, BLOCK_BT)
    mask = cols < tl.minimum(n_live_blks, max_blocks)
    val = tl.load(
        src_btable_ptr + slot * src_btable_stride + cols,
        mask=mask,
        other=0,
    )
    tl.store(dst_btable_ptr + row * dst_btable_stride + cols, val, mask=mask)


def age_priority_compact(
    active_slots: torch.Tensor,
    num_active: int,
    stalled_pool: torch.Tensor,
    wait_age_pool: torch.Tensor,
    chunk_lens_pool: torch.Tensor,
    src_block_table: torch.Tensor,
    block_size: int,
    event_cap: int,
    out_glob_slots: torch.Tensor,
    out_glob_pos: torch.Tensor,
    out_glob_seqlens: torch.Tensor,
    out_glob_slot_map: torch.Tensor,
    out_glob_btable: torch.Tensor,
    out_due_count: torch.Tensor,
    use_age_priority: bool = True,
) -> None:
    """Compact up to `event_cap` due slots into static global attention buffers."""
    max_n = max(int(num_active), int(event_cap), 16)
    block_b = max(16, triton.next_power_of_2(max_n))
    max_blocks = int(out_glob_btable.shape[1])
    cap = int(event_cap)
    _age_priority_compact_kernel[(1,)](
        active_slots,
        int(num_active),
        stalled_pool,
        wait_age_pool,
        chunk_lens_pool,
        src_block_table,
        src_block_table.stride(0),
        out_glob_slots,
        out_glob_pos,
        out_glob_seqlens,
        out_glob_slot_map,
        out_due_count,
        int(block_size),
        EVENT_CAP=cap,
        BLOCK_B=block_b,
        USE_AGE_PRIORITY=bool(use_age_priority),
        num_warps=4,
    )
    block_bt = 128
    _gather_compact_btable_kernel[(cap, triton.cdiv(max_blocks, block_bt))](
        out_glob_slots,
        out_glob_seqlens,
        src_block_table,
        src_block_table.stride(0),
        out_glob_btable,
        out_glob_btable.stride(0),
        max_blocks,
        int(block_size),
        BLOCK_BT=block_bt,
    )


@triton.jit
def _gather_group_slot_map_kernel(
    glob_slots_ptr,
    glob_pos_ptr,
    src_btable_ptr,
    src_btable_stride,
    out_slot_map_ptr,
    cap,
    block_size,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_b = offs < cap
    slot = tl.load(glob_slots_ptr + offs, mask=in_b, other=-1).to(tl.int64)
    pos = tl.load(glob_pos_ptr + offs, mask=in_b, other=0).to(tl.int64)
    valid = in_b & (slot >= 0)
    blk_col = pos // block_size
    blk_off = pos % block_size
    phys_blk = tl.load(
        src_btable_ptr + tl.maximum(slot, 0) * src_btable_stride + blk_col,
        mask=valid,
        other=0,
    ).to(tl.int64)
    smap = tl.where(valid, phys_blk * block_size + blk_off, -1)
    tl.store(out_slot_map_ptr + offs, smap, mask=in_b)


def gather_group_kv_metadata(
    glob_slots: torch.Tensor,
    glob_pos: torch.Tensor,
    glob_seqlens: torch.Tensor,
    src_block_table: torch.Tensor,
    out_slot_map: torch.Tensor,
    out_btable: torch.Tensor,
    block_size: int,
) -> None:
    """Populate `(slot_mapping, block_table)` for an extra KV cache group inside CUDA
    Graphs.
    """
    cap = int(glob_slots.shape[0])
    max_blocks = int(out_btable.shape[1])
    _gather_group_slot_map_kernel[(triton.cdiv(cap, 64),)](
        glob_slots,
        glob_pos,
        src_block_table,
        src_block_table.stride(0),
        out_slot_map,
        cap,
        int(block_size),
        BLOCK=64,
    )
    block_bt = 128
    _gather_compact_btable_kernel[(cap, triton.cdiv(max_blocks, block_bt))](
        glob_slots,
        glob_seqlens,
        src_block_table,
        src_block_table.stride(0),
        out_btable,
        out_btable.stride(0),
        max_blocks,
        int(block_size),
        BLOCK_BT=block_bt,
    )


@triton.jit
def _fused_exact_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    s0,
    s1,
    n1,
    d_col,
    eps,
    QWEN_ROUND: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < d_col

    in_base = x_ptr + pid_0 * s0 + pid_1 * s1
    out_base = out_ptr + (pid_0 * n1 + pid_1) * d_col

    xf = tl.load(in_base + offs, mask=mask, other=0.0).to(tl.float32)
    inv_rms = 1.0 / tl.sqrt(tl.sum(xf * xf, axis=0) / d_col + eps)
    normed = xf * inv_rms

    if QWEN_ROUND:
        w = tl.load(w_ptr + offs, mask=mask, other=0.0)
        res = normed.to(out_ptr.dtype.element_ty) * w
    else:
        wf = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        res = (normed * wf).to(out_ptr.dtype.element_ty)
    tl.store(out_base + offs, res, mask=mask)


def fused_exact_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    qwen_rounding: bool = False,
) -> torch.Tensor:
    """Single-launch strided 2D/3D RMSNorm matching OLMo-2 and Qwen-3 rounding."""
    d_col = int(x.shape[-1])
    if x.ndim == 2:
        n0, n1 = int(x.shape[0]), 1
        s0, s1 = int(x.stride(0)), 0
        out = torch.empty((n0, d_col), device=x.device, dtype=x.dtype)
    else:
        assert x.ndim == 3
        n0, n1 = int(x.shape[0]), int(x.shape[1])
        s0, s1 = int(x.stride(0)), int(x.stride(1))
        out = torch.empty((n0, n1, d_col), device=x.device, dtype=x.dtype)
    if n0 == 0 or n1 == 0:
        return out
    assert x.stride(-1) == 1
    _fused_exact_rmsnorm_kernel[(n0, n1)](
        x,
        weight,
        out,
        s0,
        s1,
        n1,
        d_col,
        float(eps),
        QWEN_ROUND=bool(qwen_rounding),
        BLOCK_D=triton.next_power_of_2(d_col),
    )
    return out


@triton.jit
def _fused_qk_neox_rope_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    q_sn,
    q_sh,
    k_sn,
    k_sh,
    cos_sn,
    sin_sn,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    HDIM: tl.constexpr,
    RO_HALF: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    HAS_PASS: tl.constexpr,
    BLOCK_PASS: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_hk = tl.program_id(1)

    offs_h = tl.arange(0, BLOCK_HALF)
    mask_h = offs_h < RO_HALF
    c = tl.load(cos_ptr + pid_n * cos_sn + offs_h, mask=mask_h, other=1.0).to(
        tl.float32
    )
    s = tl.load(sin_ptr + pid_n * sin_sn + offs_h, mask=mask_h, other=0.0).to(
        tl.float32
    )

    if pid_hk < HQ:
        src_base = q_ptr + pid_n * q_sn + pid_hk * q_sh
        dst_base = q_out_ptr + (pid_n * HQ + pid_hk) * HDIM
    else:
        kh = pid_hk - HQ
        src_base = k_ptr + pid_n * k_sn + kh * k_sh
        dst_base = k_out_ptr + (pid_n * HKV + kh) * HDIM

    x1 = tl.load(src_base + offs_h, mask=mask_h, other=0.0).to(tl.float32)
    x2 = tl.load(src_base + RO_HALF + offs_h, mask=mask_h, other=0.0).to(tl.float32)
    r1 = (x1 * c - x2 * s).to(q_out_ptr.dtype.element_ty)
    r2 = (x2 * c + x1 * s).to(q_out_ptr.dtype.element_ty)
    tl.store(dst_base + offs_h, r1, mask=mask_h)
    tl.store(dst_base + RO_HALF + offs_h, r2, mask=mask_h)

    if HAS_PASS:
        ro_dim = 2 * RO_HALF
        offs_p = tl.arange(0, BLOCK_PASS)
        mask_p = (ro_dim + offs_p) < HDIM
        xp = tl.load(src_base + ro_dim + offs_p, mask=mask_p, other=0.0)
        tl.store(dst_base + ro_dim + offs_p, xp, mask=mask_p)


def fused_qk_neox_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    ro_half: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch strided-to-contiguous full/partial NeoX RoPE over `q` and `k`."""
    n_tok, h_q, h_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    h_kv = int(k.shape[1])
    q_out = torch.empty((n_tok, h_q, h_dim), device=q.device, dtype=q.dtype)
    k_out = torch.empty((n_tok, h_kv, h_dim), device=k.device, dtype=k.dtype)
    if n_tok == 0:
        return q_out, k_out
    assert q.stride(-1) == 1 and k.stride(-1) == 1
    ro_dim = 2 * int(ro_half)
    pass_dim = max(0, h_dim - ro_dim)
    _fused_qk_neox_rope_kernel[(n_tok, h_q + h_kv)](
        q,
        k,
        cos,
        sin,
        q_out,
        k_out,
        int(q.stride(0)),
        int(q.stride(1)),
        int(k.stride(0)),
        int(k.stride(1)),
        int(cos.stride(0)),
        int(sin.stride(0)),
        HQ=h_q,
        HKV=h_kv,
        HDIM=h_dim,
        RO_HALF=int(ro_half),
        BLOCK_HALF=triton.next_power_of_2(max(1, int(ro_half))),
        HAS_PASS=(pass_dim > 0),
        BLOCK_PASS=triton.next_power_of_2(max(1, pass_dim)),
    )
    return q_out, k_out

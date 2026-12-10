# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph-safe 64-token exact BF16 recent-token tail ring backed by vLLM's BlockPool.

During autoregressive decode, newly generated tokens arrive one slot at a time (N < 64).
This module stores each active sequence's trailing 1..63 rotated (K, V) tokens in exact
BF16 inside `extra_blocks_per_req` BlockPool blocks (`tail_blk_table`) and atomically
DC-flushes each completed 64-token sub-block (`seq_len % 64 == 0`) into `kv_cache`.
"""

from __future__ import annotations

import torch

from vllm.v1.attention.ops.manifold.format import (
    LM_DELTA,
    ManifoldPreset,
    dc_subblock_size,
    get_lloyd_max_5b_pos,
    get_lloyd_max_codebook,
    subblock_layout,
)
from vllm.v1.attention.ops.manifold.triton_store import (
    HAVE_TRITON,
    as_planar_subblocks,
)

TAIL_SUB_BLK = 64
# At most 8 BlockPool blocks per 64-tok BF16 tail (2b -> 8; 4b/5b -> 4; hybrid -> 1)
MAX_BP_TAIL_BLOCKS = 8


def compute_bp_tail_layout(
    block_size: int, slot_size: int, head_dim: int
) -> tuple[int, int]:
    """Return `(k_tail_blocks, toks_per_blk)` for storing a 64-token BF16 (K, V) tail
    inside vLLM's pre-allocated `BlockPool` / `kv_cache` blocks."""
    if block_size < TAIL_SUB_BLK or slot_size <= 0 or head_dim <= 0:
        return 0, 0
    toks_per_blk = (int(block_size) * int(slot_size)) // (4 * int(head_dim))
    if toks_per_blk <= 0:
        return 0, 0
    k_tail = (TAIL_SUB_BLK + toks_per_blk - 1) // toks_per_blk
    return min(MAX_BP_TAIL_BLOCKS, k_tail), toks_per_blk


def _bp_tail_copy(
    kv_cache: torch.Tensor,
    tail_blk_row: torch.Tensor,
    start_t: int,
    n: int,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    toks_per_blk: int,
    write: bool,
) -> bool:
    if n <= 0 or toks_per_blk <= 0:
        return False
    num_blocks = kv_cache.shape[0]
    Hk, D = k_buf.shape[1], k_buf.shape[2]
    kv_flat = kv_cache.view(num_blocks, -1).view(torch.bfloat16)
    blks = tail_blk_row.tolist()
    tok_elems = 2 * Hk * D
    cur = 0
    while cur < n:
        t = start_t + cur
        bi = t // toks_per_blk
        off = t - bi * toks_per_blk
        if bi >= len(blks):
            return False
        phys = int(blks[bi])
        if phys <= 0 or phys >= num_blocks:
            return False
        take = min(n - cur, toks_per_blk - off)
        view = kv_flat[phys, off * tok_elems : (off + take) * tok_elems].view(
            take, 2, Hk, D
        )
        if write:
            view[:, 0].copy_(k_buf[cur : cur + take])
            view[:, 1].copy_(v_buf[cur : cur + take])
        else:
            k_buf[cur : cur + take].copy_(view[:, 0])
            v_buf[cur : cur + take].copy_(view[:, 1])
        cur += take
    return True


def bp_tail_write_slice(
    kv_cache: torch.Tensor,
    tail_blk_row: torch.Tensor,
    start_t: int,
    k_slice: torch.Tensor,
    v_slice: torch.Tensor,
    toks_per_blk: int,
) -> None:
    """Copy rotated BF16 (K, V) tokens `[start_t, start_t + n)` into BlockPool tail."""
    _bp_tail_copy(
        kv_cache,
        tail_blk_row,
        start_t,
        k_slice.shape[0],
        k_slice,
        v_slice,
        toks_per_blk,
        write=True,
    )


def bp_tail_read_slice(
    kv_cache: torch.Tensor,
    tail_blk_row: torch.Tensor,
    start_t: int,
    end_t: int,
    k_dst: torch.Tensor,
    v_dst: torch.Tensor,
    toks_per_blk: int,
) -> bool:
    """Read rotated BF16 (K, V) tokens `[start_t, end_t)` from BlockPool tail."""
    return _bp_tail_copy(
        kv_cache,
        tail_blk_row,
        start_t,
        end_t - start_t,
        k_dst,
        v_dst,
        toks_per_blk,
        write=False,
    )


if HAVE_TRITON:
    import triton
    import triton.language as tl

    from vllm.v1.attention.ops.manifold.triton_store import _quant_pack_2d

    @triton.jit
    def _manifold_tail_append_kernel(
        k_rot_ptr,
        v_rot_ptr,
        block_table_ptr,
        seq_lens_ptr,
        blk_to_sink_ptr,
        sink_k_ptr,
        sink_v_ptr,
        kv_bf16_ptr,
        tail_blk_table_ptr,
        stride_kb,
        stride_kh,
        stride_vb,
        stride_vh,
        stride_btb,
        stride_sks,
        stride_skt,
        stride_skh,
        stride_ts,
        stride_tt,
        stride_th,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        TOKS_PER_BLK: tl.constexpr,
        STRIDE_TBT: tl.constexpr,
        HK_CONST: tl.constexpr,
    ):
        """Graph-safe 1-token append into BlockPool-backed 64-token exact BF16 tail."""
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        seq_len = tl.load(seq_lens_ptr + pid_b)
        if seq_len <= 0:
            return
        pos = seq_len - 1
        off = pos & 63
        offs_d = tl.arange(0, HEAD_DIM)
        kv = tl.load(k_rot_ptr + pid_b * stride_kb + pid_h * stride_kh + offs_d).to(
            tl.bfloat16
        )
        vv = tl.load(v_rot_ptr + pid_b * stride_vb + pid_h * stride_vh + offs_d).to(
            tl.bfloat16
        )
        if HAS_EXACT_SINKS and pos < 4:
            blk0 = tl.load(block_table_ptr + pid_b * stride_btb).to(tl.int64)
            s_slot = tl.load(blk_to_sink_ptr + blk0)
            if s_slot >= 0:
                sk_off = s_slot * stride_sks + pos * stride_skt + pid_h * stride_skh
                tl.store(sink_k_ptr + sk_off + offs_d, kv)
                tl.store(sink_v_ptr + sk_off + offs_d, vv)

        tb_i = off // TOKS_PER_BLK
        tb_off = off - tb_i * TOKS_PER_BLK
        t_phys = tl.load(tail_blk_table_ptr + pid_b * STRIDE_TBT + tb_i).to(tl.int64)
        if t_phys <= 0:
            return
        kt = kv_bf16_ptr + t_phys * stride_ts + tb_off * stride_tt + pid_h * stride_th
        tl.store(kt + offs_d, kv)
        tl.store(kt + HK_CONST * HEAD_DIM + offs_d, vv)

    @triton.jit
    def _manifold_tail_flush_kernel(
        block_table_ptr,
        seq_lens_ptr,
        kv_bf16_ptr,
        tail_blk_table_ptr,
        kv_sub_ptr,
        cb_ptr,
        thr_ptr,
        stride_btb,
        stride_ts,
        stride_tt,
        stride_th,
        stride_cb,
        stride_cs,
        stride_ch,
        K_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        KMU_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        INV_ONE_MINUS_DELTA_K: tl.constexpr,
        INV_ONE_MINUS_DELTA_V: tl.constexpr,
        TOKS_PER_BLK: tl.constexpr,
        STRIDE_TBT: tl.constexpr,
        HK_CONST: tl.constexpr,
    ):
        """Graph-safe tiled online DC-centered 2/4/5-bit flush from BlockPool tail."""
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        seq_len = tl.load(seq_lens_ptr + pid_b)
        if seq_len <= 0 or (seq_len & 63) != 0:
            return
        if tl.load(tail_blk_table_ptr + pid_b * STRIDE_TBT) <= 0:
            return

        pos_last = seq_len - 1
        sub_idx = pos_last // 64
        blk_idx = pos_last // BLOCK_SIZE
        sub_in_blk = (pos_last - blk_idx * BLOCK_SIZE) // 64
        phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx).to(tl.int64)
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )

        offs_d = tl.arange(0, HEAD_DIM)
        is_sub0 = sub_idx == 0
        inv_cnt = tl.where(is_sub0, 1.0 / 60.0, 1.0 / 64.0)
        TILE_T: tl.constexpr = 8 if HEAD_DIM >= 256 else 16

        k_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        v_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        for tb in tl.static_range(0, 64, TILE_T):
            offs_t = tb + tl.arange(0, TILE_T)
            w = tl.where((not is_sub0) | (offs_t >= 4), 1.0, 0.0)[:, None]
            tb_i = offs_t // TOKS_PER_BLK
            tb_off = offs_t - tb_i * TOKS_PER_BLK
            t_phys = tl.load(tail_blk_table_ptr + pid_b * STRIDE_TBT + tb_i).to(
                tl.int64
            )
            kt = (
                kv_bf16_ptr
                + t_phys[:, None] * stride_ts
                + tb_off[:, None] * stride_tt
                + pid_h * stride_th
            )
            k_sum += tl.sum(tl.load(kt + offs_d[None, :]).to(tl.float32) * w, axis=0)
            v_sum += tl.sum(
                tl.load(kt + HK_CONST * HEAD_DIM + offs_d[None, :]).to(tl.float32) * w,
                axis=0,
            )

        kmu_ptr = (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))
        vmu_ptr = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
        tl.store(
            kmu_ptr + offs_d,
            tl.maximum(tl.minimum(k_sum * inv_cnt, 65504.0), -65504.0).to(tl.float16),
        )
        tl.store(
            vmu_ptr + offs_d,
            tl.maximum(tl.minimum(v_sum * inv_cnt, 65504.0), -65504.0).to(tl.float16),
        )

        for tb in tl.static_range(0, 64, TILE_T):
            offs_t = tb + tl.arange(0, TILE_T)
            _quant_pack_2d(
                kv_bf16_ptr,
                offs_t,
                0,
                pid_h,
                0,
                kmu_ptr,
                sub_base,
                offs_t,
                cb_ptr,
                thr_ptr,
                CODES_OFF=K_OFF,
                SC_OFF=KSC_OFF,
                TILE_T=TILE_T,
                HEAD_DIM=HEAD_DIM,
                BITS=BITS,
                USE_PROJ_EXACT=USE_PROJ_EXACT,
                INV_ONE_MINUS_DELTA=INV_ONE_MINUS_DELTA_K,
                HAS_MU=True,
                BP_TAIL_MODE=True,
                TAIL_BLK_PTR=tail_blk_table_ptr,
                PID_B=pid_b,
                STRIDE_TBT=STRIDE_TBT,
                TOKS_PER_BLK=TOKS_PER_BLK,
                STRIDE_TS=stride_ts,
                STRIDE_TT=stride_tt,
                STRIDE_TH=stride_th,
                V_OFFSET=0,
            )
            _quant_pack_2d(
                kv_bf16_ptr,
                offs_t,
                0,
                pid_h,
                0,
                vmu_ptr,
                sub_base,
                offs_t,
                cb_ptr,
                thr_ptr,
                CODES_OFF=V_OFF,
                SC_OFF=VSC_OFF,
                TILE_T=TILE_T,
                HEAD_DIM=HEAD_DIM,
                BITS=BITS,
                USE_PROJ_EXACT=V_USE_PROJ_EXACT,
                INV_ONE_MINUS_DELTA=INV_ONE_MINUS_DELTA_V,
                HAS_MU=True,
                BP_TAIL_MODE=True,
                TAIL_BLK_PTR=tail_blk_table_ptr,
                PID_B=pid_b,
                STRIDE_TBT=STRIDE_TBT,
                TOKS_PER_BLK=TOKS_PER_BLK,
                STRIDE_TS=stride_ts,
                STRIDE_TT=stride_tt,
                STRIDE_TH=stride_th,
                V_OFFSET=HK_CONST * HEAD_DIM,
            )


def _launch_tail_flush(
    kv_cache: torch.Tensor,
    bt: torch.Tensor,
    sl: torch.Tensor,
    tbt: torch.Tensor,
    head_dim: int,
    preset: ManifoldPreset,
    toks_per_blk: int,
) -> None:
    B = bt.shape[0]
    block_size, Hk, ss = kv_cache.shape[1], kv_cache.shape[2], kv_cache.shape[3]
    kv_sub4d = as_planar_subblocks(kv_cache, TAIL_SUB_BLK)
    layout = subblock_layout(head_dim, preset, sub_blk=TAIL_SUB_BLK)
    cb, thr = (
        get_lloyd_max_5b_pos(kv_cache.device)
        if preset.k_bits == 5
        else get_lloyd_max_codebook(preset.k_bits, kv_cache.device)
    )
    _manifold_tail_flush_kernel[(B, Hk)](
        bt,
        sl,
        kv_cache.view(torch.bfloat16),
        tbt,
        kv_sub4d,
        cb,
        thr,
        bt.stride(0),
        (block_size * Hk * ss) // 2,
        2 * Hk * head_dim,
        head_dim,
        kv_sub4d.stride(0),
        kv_sub4d.stride(1),
        kv_sub4d.stride(2),
        K_OFF=layout["k_codes"][0],
        V_OFF=layout["v_codes"][0],
        KSC_OFF=layout["k_sc"][0],
        VSC_OFF=layout["v_sc"][0],
        KMU_OFF=layout["k_mu"][0],
        VMU_OFF=layout["v_mu"][0],
        BLOCK_SIZE=block_size,
        HEAD_DIM=head_dim,
        BITS=preset.k_bits,
        USE_PROJ_EXACT=preset.use_proj_exact,
        V_USE_PROJ_EXACT=preset.v_use_proj_exact,
        INV_ONE_MINUS_DELTA_K=(1.0 / (1.0 - LM_DELTA[preset.k_bits]))
        if preset.k_unbiased
        else 1.0,
        INV_ONE_MINUS_DELTA_V=(1.0 / (1.0 - LM_DELTA[preset.v_bits]))
        if preset.v_unbiased
        else 1.0,
        TOKS_PER_BLK=toks_per_blk,
        STRIDE_TBT=tbt.stride(0),
        HK_CONST=Hk,
    )


def manifold_tail_update_and_flush(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    R_v: torch.Tensor,
    R_k: torch.Tensor,
    preset: ManifoldPreset,
    tail_blk_table: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
) -> None:
    """Graph-safe decode update: append rotated BF16 (K, V) to BlockPool tail and
    atomically DC-flush complete 64-token sub-blocks into `kv_cache`."""
    B, Hk, D = key.shape
    block_size, ss = kv_cache.shape[1], kv_cache.shape[3]
    if tail_blk_table is None or B == 0 or dc_subblock_size(block_size) != TAIL_SUB_BLK:
        return
    k_tail, toks_per_blk = compute_bp_tail_layout(block_size, ss, D)
    on_gpu = key.is_cuda or getattr(key, "is_xpu", False)
    if (
        k_tail <= 0
        or toks_per_blk <= 0
        or not (
            HAVE_TRITON
            and on_gpu
            and (D & (D - 1)) == 0
            and preset.k_bits == preset.v_bits
        )
    ):
        return

    k_rot = torch.matmul(
        key.float(), R_k.to(device=key.device, dtype=torch.float32)
    ).contiguous()
    v_rot = torch.matmul(
        value.float(), R_v.to(device=key.device, dtype=torch.float32)
    ).contiguous()
    bt = block_table.to(torch.int32).contiguous()
    sl = seq_lens.to(torch.int32).contiguous()
    tbt = tail_blk_table.to(torch.int32).contiguous()

    has_exact_sinks = (
        blk_to_sink is not None and sink_k is not None and sink_v is not None
    )
    b2s_ptr = blk_to_sink if blk_to_sink is not None and has_exact_sinks else sl
    sk_ptr = sink_k if sink_k is not None and has_exact_sinks else k_rot
    sv_ptr = sink_v if sink_v is not None and has_exact_sinks else v_rot

    _manifold_tail_append_kernel[(B, Hk)](
        k_rot,
        v_rot,
        bt,
        sl,
        b2s_ptr,
        sk_ptr,
        sv_ptr,
        kv_cache.view(torch.bfloat16),
        tbt,
        k_rot.stride(0),
        k_rot.stride(1),
        v_rot.stride(0),
        v_rot.stride(1),
        bt.stride(0),
        sk_ptr.stride(0) if has_exact_sinks else 0,
        sk_ptr.stride(1) if has_exact_sinks else 0,
        sk_ptr.stride(2) if has_exact_sinks else 0,
        (block_size * Hk * ss) // 2,
        2 * Hk * D,
        D,
        BLOCK_SIZE=block_size,
        HEAD_DIM=D,
        HAS_EXACT_SINKS=has_exact_sinks,
        TOKS_PER_BLK=toks_per_blk,
        STRIDE_TBT=tbt.stride(0),
        HK_CONST=Hk,
    )
    _launch_tail_flush(kv_cache, bt, sl, tbt, D, preset, toks_per_blk)


def manifold_tail_flush_subblock(
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    completed_seq_len: int,
    preset: ManifoldPreset,
    head_dim: int,
    tail_blk_row: torch.Tensor | None = None,
) -> None:
    """Flush a single completed 64-token tail sub-block (continuation prefill)."""
    block_size, ss = kv_cache.shape[1], kv_cache.shape[3]
    if (
        tail_blk_row is None
        or completed_seq_len <= 0
        or (completed_seq_len & 63) != 0
        or dc_subblock_size(block_size) != TAIL_SUB_BLK
        or not HAVE_TRITON
        or not (kv_cache.is_cuda or getattr(kv_cache, "is_xpu", False))
        or (head_dim & (head_dim - 1)) != 0
        or preset.k_bits != preset.v_bits
    ):
        return
    k_tail, toks_per_blk = compute_bp_tail_layout(block_size, ss, head_dim)
    if k_tail <= 0 or toks_per_blk <= 0:
        return
    bt = block_table_row.unsqueeze(0).to(torch.int32).contiguous()
    sl = torch.tensor([completed_seq_len], device=kv_cache.device, dtype=torch.int32)
    tbt = tail_blk_row.unsqueeze(0).to(torch.int32).contiguous()
    _launch_tail_flush(kv_cache, bt, sl, tbt, head_dim, preset, toks_per_blk)

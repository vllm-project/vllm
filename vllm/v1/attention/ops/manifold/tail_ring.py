# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph-safe 64-token exact BF16 recent-token ring buffer and online sub-block DC
flush.

During autoregressive decode, newly generated tokens arrive one slot at a time (N < 64).
Without a recent-token buffer, decode blocks would be quantized immediately without
per-block DC centering, causing cumulative drift at 2 bits on long Chain-of-Thought
generation. This module maintains one exact BF16 rotated sub-block buffer (64 tokens)
per active sequence slot:

  1. Append (every decode step, graph-safe): stores rotated (K, V) losslessly into
     `tail_k/v[s_slot, pos % 64]` and marks `tail_valid_sub[s_slot] = pos // 64`
     when `pos % 64 == 0`.
  2. Online DC flush (when `seq_len % 64 == 0`, graph-safe): computes the exact
     64-token FP16 rotated DC means (excluding sinks 0..3 on sub-block 0), computes
     0-byte sign-bit gates `g_t` and exact finite-D projection scales `s_t*`, and
     writes the complete planar 2b/4b/5b sub-block into `kv_cache`.
  3. Decode attention (`triton_decode.py` split 0): attends directly to the 1..63
     exact BF16 tail tokens whenever `(seq_len % 64) != 0` and `tail_valid_sub`
     matches `(seq_len - 1) // 64`.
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
TAIL_CHUNK_SLOTS = 8
TAIL_CHUNK_SHIFT = 3
MAX_TAIL_CHUNKS = (
    64  # Up to 512 concurrent tail slots via 512-byte static uint64 pointer table
)
# At most 8 BlockPool blocks per 64-tok BF16 tail (2b D=128/256 -> 8; 4b/5b -> 4; hybrid
# -> 1)
MAX_BP_TAIL_BLOCKS = 8


def compute_bp_tail_layout(
    block_size: int, slot_size: int, head_dim: int
) -> tuple[int, int]:
    """Return `(k_tail_blocks, toks_per_blk)` for storing a 64-token BF16 (K, V) tail
    directly inside vLLM's pre-allocated `BlockPool` / `kv_cache` blocks.

    Each physical block holds `block_size * slot_size` bytes per KV head, while one
    exact
    BF16 (K, V) token uses `4 * head_dim` bytes per KV head. Storing `toks_per_blk`
    whole
    tokens per block guarantees 256-byte-aligned contiguous (Hkv, D) BF16 slices with
    zero
    out-of-band allocations and full vLLM scheduler preemption safety.
    """
    if block_size < TAIL_SUB_BLK or slot_size <= 0 or head_dim <= 0:
        return 0, 0
    blk_bytes_per_head = int(block_size) * int(slot_size)
    tok_bytes_per_head = 4 * int(head_dim)
    toks_per_blk = blk_bytes_per_head // tok_bytes_per_head
    if toks_per_blk <= 0:
        return 0, 0
    k_tail = (TAIL_SUB_BLK + toks_per_blk - 1) // toks_per_blk
    return min(MAX_BP_TAIL_BLOCKS, k_tail), toks_per_blk


def bp_tail_write_slice(
    kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size) uint8
    tail_blk_row: torch.Tensor,  # (K_tail,) int32
    start_t: int,  # 0..63
    k_slice: torch.Tensor,  # (n, Hk, D) bf16
    v_slice: torch.Tensor,  # (n, Hk, D) bf16
    toks_per_blk: int,
) -> None:
    """Copy rotated BF16 (K, V) tokens `[start_t, start_t + n)` into BlockPool tail
    blocks."""
    n, Hk, D = k_slice.shape
    if n <= 0 or toks_per_blk <= 0:
        return
    num_blocks = kv_cache.shape[0]
    kv_flat = kv_cache.view(num_blocks, -1).view(torch.bfloat16)
    blks = tail_blk_row.tolist()
    tok_elems = 2 * Hk * D
    cur = 0
    while cur < n:
        t = start_t + cur
        bi = t // toks_per_blk
        off = t - bi * toks_per_blk
        if bi >= len(blks):
            break
        phys = int(blks[bi])
        if phys <= 0 or phys >= num_blocks:
            break
        take = min(n - cur, toks_per_blk - off)
        dst = kv_flat[phys, off * tok_elems : (off + take) * tok_elems].view(
            take, 2, Hk, D
        )
        dst[:, 0].copy_(k_slice[cur : cur + take])
        dst[:, 1].copy_(v_slice[cur : cur + take])
        cur += take


def bp_tail_read_slice(
    kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size) uint8
    tail_blk_row: torch.Tensor,  # (K_tail,) int32
    start_t: int,
    end_t: int,
    k_dst: torch.Tensor,  # (end_t - start_t, Hk, D) bf16
    v_dst: torch.Tensor,  # (end_t - start_t, Hk, D) bf16
    toks_per_blk: int,
) -> bool:
    """Read rotated BF16 (K, V) tokens `[start_t, end_t)` from BlockPool blocks."""
    n = end_t - start_t
    if n <= 0 or toks_per_blk <= 0:
        return False
    num_blocks = kv_cache.shape[0]
    Hk, D = k_dst.shape[1], k_dst.shape[2]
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
        src = kv_flat[phys, off * tok_elems : (off + take) * tok_elems].view(
            take, 2, Hk, D
        )
        k_dst[cur : cur + take].copy_(src[:, 0])
        v_dst[cur : cur + take].copy_(src[:, 1])
        cur += take
    return True


class PagedTailPool:
    """CUDA/XPU-graph-safe on-demand paged 64-token BF16 tail pool.

    Avoids pre-allocating `max_num_seqs + 4` uncompressed BF16 tail slots at engine
    init
    (which would consume 2.43 GiB on 36-layer Qwen3-4B at vLLM's default
    max_num_seqs=256).
    Instead, each layer allocates only `init_slots` (default 16 slots = 2 chunks =
    0.15 GiB)
    upfront and grows lazily in 8-slot chunks as active concurrency increases. Because
    the
    device pointer tables `k_ptrs` / `v_ptrs` (uint64) and tag arrays `owner_blk`
    /
    `valid_sub` keep fixed GPU addresses, captured CUDA/XPU graphs remain valid
    without
    recapture when new chunks are added.
    """

    def __init__(
        self,
        max_slots: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device | str,
        init_slots: int = 16,
    ) -> None:
        self.device = torch.device(device)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.max_chunks = min(
            MAX_TAIL_CHUNKS,
            max(1, (int(max_slots) + TAIL_CHUNK_SLOTS - 1) // TAIL_CHUNK_SLOTS),
        )
        self.max_slots = self.max_chunks * TAIL_CHUNK_SLOTS
        self.k_ptrs = torch.zeros(
            (self.max_chunks,), device=self.device, dtype=torch.uint64
        )
        self.v_ptrs = torch.zeros(
            (self.max_chunks,), device=self.device, dtype=torch.uint64
        )
        self.owner_blk = torch.full(
            (self.max_slots,), -1, device=self.device, dtype=torch.int32
        )
        self.valid_sub = torch.full(
            (self.max_slots,), -1, device=self.device, dtype=torch.int32
        )
        self.k_chunks: list[torch.Tensor] = []
        self.v_chunks: list[torch.Tensor] = []
        self.ensure_slots(min(self.max_slots, max(TAIL_CHUNK_SLOTS, int(init_slots))))

    @property
    def allocated_slots(self) -> int:
        return len(self.k_chunks) * TAIL_CHUNK_SLOTS

    def ensure_slots(self, needed_slots: int) -> int:
        """Lazily allocate 8-slot BF16 chunks up to `needed_slots` (capped at
        `max_slots`)."""
        target = min(self.max_slots, int(needed_slots))
        need_chunks = (target + TAIL_CHUNK_SLOTS - 1) // TAIL_CHUNK_SLOTS
        while len(self.k_chunks) < need_chunks:
            try:
                kc = torch.zeros(
                    (TAIL_CHUNK_SLOTS, TAIL_SUB_BLK, self.num_kv_heads, self.head_dim),
                    device=self.device,
                    dtype=torch.bfloat16,
                )
                vc = torch.zeros(
                    (TAIL_CHUNK_SLOTS, TAIL_SUB_BLK, self.num_kv_heads, self.head_dim),
                    device=self.device,
                    dtype=torch.bfloat16,
                )
            except RuntimeError:
                break
            cid = len(self.k_chunks)
            self.k_chunks.append(kc)
            self.v_chunks.append(vc)
            import struct

            k_u64 = torch.frombuffer(
                bytearray(struct.pack("<Q", kc.data_ptr())), dtype=torch.uint64
            )
            v_u64 = torch.frombuffer(
                bytearray(struct.pack("<Q", vc.data_ptr())), dtype=torch.uint64
            )
            self.k_ptrs[cid : cid + 1].copy_(k_u64)
            self.v_ptrs[cid : cid + 1].copy_(v_u64)
        return self.allocated_slots

    def slot_views(self, slot: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(64, Hk, D)` BF16 views for a single slot (allocating its chunk if
        needed)."""
        if slot >= self.allocated_slots:
            self.ensure_slots(slot + 1)
        cid = slot >> TAIL_CHUNK_SHIFT
        coff = slot & (TAIL_CHUNK_SLOTS - 1)
        return self.k_chunks[cid][coff], self.v_chunks[cid][coff]


if HAVE_TRITON:
    import triton
    import triton.language as tl

    from vllm.v1.attention.ops.manifold.triton_store import (
        _bsearch_4b,
        _pack_sc_gate_i16,
    )

    @triton.jit
    def _fp32_to_fp8_e4m3_u8(x):
        """Portable IEEE-754 fp32 -> FP8 E4M3FN uint8 (round-to-nearest-even, clamp
        ±448)."""
        xf = tl.maximum(tl.minimum(x.to(tl.float32), 448.0), -448.0)
        bits = xf.to(tl.uint32, bitcast=True)
        sign = (bits >> 24) & 0x80
        abs_b = bits & 0x7FFFFFFF
        exp = (abs_b >> 23).to(tl.int32) - 127
        mant = abs_b & 0x7FFFFF

        # Normal FP8 E4M3 range: exp in [-6, 8] -> biased e in [1, 15]
        # Subnormal range: exp in [-9, -7] -> e = 0, m = round((1.mant) * 2^(exp + 9))
        # Underflow: exp < -9 -> 0
        e_norm = exp + 7
        # Round mantissa (23 -> 3 bits): add 0x80000 with ties-to-even
        lsb = (mant >> 20) & 1
        m_round = (mant + 0x7FFFF + lsb) >> 20
        carry = m_round >> 3
        e_out = e_norm + carry.to(tl.int32)
        m_out = tl.where(carry != 0, 0, m_round & 7)
        # Clamp max normal (e=15, m=6 -> 448.0; m=7 is NaN in E4M3FN)
        m_out = tl.where((e_out >= 15) & (m_out > 6), 6, m_out)
        e_out = tl.minimum(e_out, 15)
        norm_u8 = ((e_out.to(tl.uint32) << 3) | m_out).to(tl.uint32)

        # Subnormal: shift (0x800000 | mant) right by (20 - (exp + 6)) = (14 - exp) ->
        # wait:
        # value = (1 + mant/2^23) * 2^exp = m_sub * 2^-9 -> m_sub = (1 + mant/2^23) *
        # 2^(exp + 9)
        # = (0x800000 | mant) >> (23 - (exp + 9)) = (0x800000 | mant) >> (14 - exp)
        full_m = 0x800000 | mant
        sh = tl.maximum(tl.minimum(14 - exp, 24), 1).to(tl.uint32)
        half = (1 << (sh - 1)).to(tl.uint32)
        sub_lsb = (full_m >> sh) & 1
        m_sub = (full_m + half - 1 + sub_lsb) >> sh
        sub_u8 = tl.where(m_sub >= 8, 8, m_sub)  # m_sub==8 becomes e=1, m=0

        mag_u8 = tl.where(
            exp >= -6,
            norm_u8,
            tl.where(exp >= -10, sub_u8, 0),
        )
        return (sign | mag_u8).to(tl.uint8)

    @triton.jit
    def _manifold_tail_append_kernel(
        k_rot_ptr,  # (B, Hk, D) fp32
        v_rot_ptr,  # (B, Hk, D) fp32
        block_table_ptr,  # (B, max_num_blocks) int32
        seq_lens_ptr,  # (B,) int32
        # (B,) int32 (collision-free dense slot id when HAS_SLOT_IDS=True)
        tail_slot_ids_ptr,
        blk_to_sink_ptr,  # (num_blocks,) int32
        sink_k_ptr,  # (max_sinks, 4, Hk, D) bf16
        sink_v_ptr,  # (max_sinks, 4, Hk, D) bf16
        tail_k_ptr,  # (TAIL_SLOTS, 64, Hk, D) bf16
        tail_v_ptr,  # (TAIL_SLOTS, 64, Hk, D) bf16
        tail_owner_blk_ptr,  # (TAIL_SLOTS,) int32
        tail_valid_sub_ptr,  # (TAIL_SLOTS,) int32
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
        TAIL_SLOTS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        HAS_SLOT_IDS: tl.constexpr,
        HAS_PAGED_TAIL: tl.constexpr = False,
        HAS_BP_TAIL: tl.constexpr = False,
        TOKS_PER_BLK: tl.constexpr = 1,
        STRIDE_TBT: tl.constexpr = 8,
        HK_CONST: tl.constexpr = 1,
    ):
        """Graph-safe 1-token append into 64-token exact BF16 tail (BlockPool or
        PagedTailPool).

        When `HAS_BP_TAIL=True`, `tail_k_ptr` is `kv_cache.view(bfloat16)` and
        `tail_v_ptr` is `tail_blk_table (B, K_tail) int32` backed directly by vLLM's
        pre-allocated `BlockPool` (zero out-of-band allocations, zero OOM hazard).
        """
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        seq_len = tl.load(seq_lens_ptr + pid_b)
        if seq_len <= 0:
            return
        pos = seq_len - 1
        sub_idx = pos // 64
        off = pos - sub_idx * 64
        blk_idx = pos // BLOCK_SIZE
        cur_phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx)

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

        if HAS_BP_TAIL:
            tb_i = off // TOKS_PER_BLK
            tb_off = off - tb_i * TOKS_PER_BLK
            t_phys = tl.load(tail_v_ptr + pid_b * STRIDE_TBT + tb_i).to(tl.int64)
            if t_phys <= 0:
                return
            kt = (
                tail_k_ptr + t_phys * stride_ts + tb_off * stride_tt + pid_h * stride_th
            )
            vt = kt + HK_CONST * HEAD_DIM
            tl.store(kt + offs_d, kv)
            tl.store(vt + offs_d, vv)
            return

        if HAS_SLOT_IDS:
            t_slot_i32 = tl.load(tail_slot_ids_ptr + pid_b)
            if t_slot_i32 < 0 or t_slot_i32 >= TAIL_SLOTS:
                return
            t_slot = t_slot_i32.to(tl.int64)
        else:
            t_slot = (cur_phys_blk % TAIL_SLOTS).to(tl.int64)

        if HAS_PAGED_TAIL:
            tk_slot_base = (
                tl.load(tail_k_ptr + (t_slot >> 3)).to(tl.pointer_type(tl.bfloat16))
                + (t_slot & 7) * stride_ts
            )
            tv_slot_base = (
                tl.load(tail_v_ptr + (t_slot >> 3)).to(tl.pointer_type(tl.bfloat16))
                + (t_slot & 7) * stride_ts
            )
        else:
            tk_slot_base = tail_k_ptr + t_slot * stride_ts
            tv_slot_base = tail_v_ptr + t_slot * stride_ts
        t_off = off * stride_tt + pid_h * stride_th
        if off == 0:
            tl.store(tk_slot_base + t_off + offs_d, kv)
            tl.store(tv_slot_base + t_off + offs_d, vv)
            if pid_h == 0:
                tl.store(tail_owner_blk_ptr + t_slot, cur_phys_blk)
                tl.store(tail_valid_sub_ptr + t_slot, sub_idx)
        else:
            owner = tl.load(tail_owner_blk_ptr + t_slot)
            vsub = tl.load(tail_valid_sub_ptr + t_slot)
            if owner == cur_phys_blk and vsub == sub_idx:
                tl.store(tk_slot_base + t_off + offs_d, kv)
                tl.store(tv_slot_base + t_off + offs_d, vv)

    @triton.jit
    def _manifold_tail_flush_2b_kernel(
        block_table_ptr,  # (B, max_num_blocks) int32
        seq_lens_ptr,  # (B,) int32
        tail_slot_ids_ptr,  # (B,) int32
        tail_k_ptr,  # (TAIL_SLOTS, 64, Hk, D) bf16
        tail_v_ptr,  # (TAIL_SLOTS, 64, Hk, D) bf16
        tail_owner_blk_ptr,  # (TAIL_SLOTS,) int32
        tail_valid_sub_ptr,  # (TAIL_SLOTS,) int32
        kv_sub_ptr,  # (num_blocks, n_sub, Hk, sub_bytes) uint8
        cb_ptr,  # (4,) fp32
        thr_ptr,  # (3,) fp32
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
        TAIL_SLOTS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        INV_ONE_MINUS_DELTA_K: tl.constexpr,
        INV_ONE_MINUS_DELTA_V: tl.constexpr,
        HAS_SLOT_IDS: tl.constexpr,
        IS_PARTIAL: tl.constexpr = False,
        HAS_PAGED_TAIL: tl.constexpr = False,
        HAS_BP_TAIL: tl.constexpr = False,
        TOKS_PER_BLK: tl.constexpr = 1,
        STRIDE_TBT: tl.constexpr = 8,
        HK_CONST: tl.constexpr = 1,
    ):
        """Graph-safe online DC-centered 2-bit flush (full 64-tok or partial)."""
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        if HAS_BP_TAIL:
            seq_len = tl.load(seq_lens_ptr + pid_b)
            if seq_len <= 0 or (seq_len & 63) != 0:
                return
            if tl.load(tail_v_ptr + pid_b * STRIDE_TBT) <= 0:
                return
            pos_last = seq_len - 1
            sub_idx = pos_last // 64
            blk_idx = pos_last // BLOCK_SIZE
            sub_in_blk = (pos_last - blk_idx * BLOCK_SIZE) // 64
            phys_blk_i32 = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx)
            t_slot = tl.zeros((), dtype=tl.int64)
            valid_len = 64
        else:
            if IS_PARTIAL:
                row_ptr = block_table_ptr + pid_b * 5
                t_slot_i32 = tl.load(row_ptr + 0)
                phys_blk_i32 = tl.load(row_ptr + 1)
                sub_in_blk = tl.load(row_ptr + 2)
                sub_idx = tl.load(row_ptr + 3)
                valid_len = tl.load(row_ptr + 4)
                if valid_len <= 0 or t_slot_i32 < 0 or t_slot_i32 >= TAIL_SLOTS:
                    return
                t_slot = t_slot_i32.to(tl.int64)
            else:
                seq_len = tl.load(seq_lens_ptr + pid_b)
                if seq_len <= 0 or (seq_len & 63) != 0:
                    return
                pos_last = seq_len - 1
                sub_idx = pos_last // 64
                blk_idx = pos_last // BLOCK_SIZE
                sub_in_blk = (pos_last - blk_idx * BLOCK_SIZE) // 64
                phys_blk_i32 = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx)
                if HAS_SLOT_IDS:
                    t_slot_i32 = tl.load(tail_slot_ids_ptr + pid_b)
                    if t_slot_i32 < 0 or t_slot_i32 >= TAIL_SLOTS:
                        return
                    t_slot = t_slot_i32.to(tl.int64)
                else:
                    t_slot = (phys_blk_i32 % TAIL_SLOTS).to(tl.int64)
                valid_len = 64
            if tl.load(tail_owner_blk_ptr + t_slot) != phys_blk_i32:
                return
            if tl.load(tail_valid_sub_ptr + t_slot) != sub_idx:
                return

        phys_blk = phys_blk_i32.to(tl.int64)
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )

        PACK_D: tl.constexpr = HEAD_DIM // 4
        offs_p = tl.arange(0, PACK_D)
        if not HAS_BP_TAIL:
            if HAS_PAGED_TAIL:
                tk_base_ptr = (
                    tl.load(tail_k_ptr + (t_slot >> 3)).to(tl.pointer_type(tl.bfloat16))
                    + (t_slot & 7) * stride_ts
                    + pid_h * stride_th
                )
                tv_base_ptr = (
                    tl.load(tail_v_ptr + (t_slot >> 3)).to(tl.pointer_type(tl.bfloat16))
                    + (t_slot & 7) * stride_ts
                    + pid_h * stride_th
                )
            else:
                tk_base_ptr = tail_k_ptr + t_slot * stride_ts + pid_h * stride_th
                tv_base_ptr = tail_v_ptr + t_slot * stride_ts + pid_h * stride_th

        # Pass 1: exact mean over valid tokens (excluding sinks 0..3 on sub_idx == 0)
        is_sub0 = sub_idx == 0
        c0_cnt = tl.where(is_sub0, 4, 0)
        cnt = valid_len - c0_cnt
        inv_cnt = tl.where(cnt > 0, 1.0 / tl.maximum(cnt, 1).to(tl.float32), 0.0)
        ks0 = tl.zeros((PACK_D,), dtype=tl.float32)
        ks1 = tl.zeros((PACK_D,), dtype=tl.float32)
        ks2 = tl.zeros((PACK_D,), dtype=tl.float32)
        ks3 = tl.zeros((PACK_D,), dtype=tl.float32)
        vs0 = tl.zeros((PACK_D,), dtype=tl.float32)
        vs1 = tl.zeros((PACK_D,), dtype=tl.float32)
        vs2 = tl.zeros((PACK_D,), dtype=tl.float32)
        vs3 = tl.zeros((PACK_D,), dtype=tl.float32)
        for t in range(0, 64):
            if ((not is_sub0) or (t >= 4)) and ((not IS_PARTIAL) or (t < valid_len)):
                if HAS_BP_TAIL:
                    tb_i = t // TOKS_PER_BLK
                    tb_off = t - tb_i * TOKS_PER_BLK
                    t_phys = tl.load(tail_v_ptr + pid_b * STRIDE_TBT + tb_i).to(
                        tl.int64
                    )
                    kt = (
                        tail_k_ptr
                        + t_phys * stride_ts
                        + tb_off * stride_tt
                        + pid_h * stride_th
                    )
                    vt = kt + HK_CONST * HEAD_DIM
                else:
                    kt = tk_base_ptr + t * stride_tt
                    vt = tv_base_ptr + t * stride_tt
                ks0 += tl.load(kt + offs_p * 4 + 0).to(tl.float32)
                ks1 += tl.load(kt + offs_p * 4 + 1).to(tl.float32)
                ks2 += tl.load(kt + offs_p * 4 + 2).to(tl.float32)
                ks3 += tl.load(kt + offs_p * 4 + 3).to(tl.float32)
                vs0 += tl.load(vt + offs_p * 4 + 0).to(tl.float32)
                vs1 += tl.load(vt + offs_p * 4 + 1).to(tl.float32)
                vs2 += tl.load(vt + offs_p * 4 + 2).to(tl.float32)
                vs3 += tl.load(vt + offs_p * 4 + 3).to(tl.float32)

        km0_f16 = tl.maximum(tl.minimum(ks0 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        km1_f16 = tl.maximum(tl.minimum(ks1 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        km2_f16 = tl.maximum(tl.minimum(ks2 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        km3_f16 = tl.maximum(tl.minimum(ks3 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        vm0_f16 = tl.maximum(tl.minimum(vs0 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        vm1_f16 = tl.maximum(tl.minimum(vs1 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        vm2_f16 = tl.maximum(tl.minimum(vs2 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        vm3_f16 = tl.maximum(tl.minimum(vs3 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )

        kmu_p = (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))
        vmu_p = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
        tl.store(kmu_p + offs_p * 4 + 0, km0_f16)
        tl.store(kmu_p + offs_p * 4 + 1, km1_f16)
        tl.store(kmu_p + offs_p * 4 + 2, km2_f16)
        tl.store(kmu_p + offs_p * 4 + 3, km3_f16)
        tl.store(vmu_p + offs_p * 4 + 0, vm0_f16)
        tl.store(vmu_p + offs_p * 4 + 1, vm1_f16)
        tl.store(vmu_p + offs_p * 4 + 2, vm2_f16)
        tl.store(vmu_p + offs_p * 4 + 3, vm3_f16)

        km0 = km0_f16.to(tl.float32)
        km1 = km1_f16.to(tl.float32)
        km2 = km2_f16.to(tl.float32)
        km3 = km3_f16.to(tl.float32)
        vm0 = vm0_f16.to(tl.float32)
        vm1 = vm1_f16.to(tl.float32)
        vm2 = vm2_f16.to(tl.float32)
        vm3 = vm3_f16.to(tl.float32)

        c0 = tl.load(cb_ptr + 0)
        c1 = tl.load(cb_ptr + 1)
        c2 = tl.load(cb_ptr + 2)
        c3 = tl.load(cb_ptr + 3)
        t0 = tl.load(thr_ptr + 0)
        t1 = tl.load(thr_ptr + 1)
        t2 = tl.load(thr_ptr + 2)

        # Pass 2: sign-bit gated DC residual + exact s_t* + 2-bit planar pack
        for t in range(0, 64):
            if (not IS_PARTIAL) or (t < valid_len):
                if HAS_BP_TAIL:
                    tb_i = t // TOKS_PER_BLK
                    tb_off = t - tb_i * TOKS_PER_BLK
                    t_phys = tl.load(tail_v_ptr + pid_b * STRIDE_TBT + tb_i).to(
                        tl.int64
                    )
                    kt = (
                        tail_k_ptr
                        + t_phys * stride_ts
                        + tb_off * stride_tt
                        + pid_h * stride_th
                    )
                    vt_bp = kt + HK_CONST * HEAD_DIM
                else:
                    kt = tk_base_ptr + t * stride_tt
                    vt_bp = tv_base_ptr + t * stride_tt
                xk0 = tl.load(kt + offs_p * 4 + 0).to(tl.float32)
                xk1 = tl.load(kt + offs_p * 4 + 1).to(tl.float32)
                xk2 = tl.load(kt + offs_p * 4 + 2).to(tl.float32)
                xk3 = tl.load(kt + offs_p * 4 + 3).to(tl.float32)
                dk0 = xk0 - km0
                dk1 = xk1 - km1
                dk2 = xk2 - km2
                dk3 = xk3 - km3
                raw_sq = tl.sum(xk0 * xk0 + xk1 * xk1 + xk2 * xk2 + xk3 * xk3, axis=0)
                res_sq = tl.sum(dk0 * dk0 + dk1 * dk1 + dk2 * dk2 + dk3 * dk3, axis=0)
                gk = (res_sq < raw_sq).to(tl.uint32)
                x0 = tl.where(gk != 0, dk0, xk0)
                x1 = tl.where(gk != 0, dk1, xk1)
                x2 = tl.where(gk != 0, dk2, xk2)
                x3 = tl.where(gk != 0, dk3, xk3)
                x_sq = tl.where(gk != 0, res_sq, raw_sq)
                inv_rms = 1.0 / tl.sqrt(x_sq / HEAD_DIM + 1e-12)
                z0 = x0 * inv_rms
                z1 = x1 * inv_rms
                z2 = x2 * inv_rms
                z3 = x3 * inv_rms
                q0 = (
                    (z0 >= t0).to(tl.uint32)
                    + (z0 >= t1).to(tl.uint32)
                    + (z0 >= t2).to(tl.uint32)
                )
                q1 = (
                    (z1 >= t0).to(tl.uint32)
                    + (z1 >= t1).to(tl.uint32)
                    + (z1 >= t2).to(tl.uint32)
                )
                q2 = (
                    (z2 >= t0).to(tl.uint32)
                    + (z2 >= t1).to(tl.uint32)
                    + (z2 >= t2).to(tl.uint32)
                )
                q3 = (
                    (z3 >= t0).to(tl.uint32)
                    + (z3 >= t1).to(tl.uint32)
                    + (z3 >= t2).to(tl.uint32)
                )
                qv0 = tl.where(
                    q0 == 0, c0, tl.where(q0 == 1, c1, tl.where(q0 == 2, c2, c3))
                )
                qv1 = tl.where(
                    q1 == 0, c0, tl.where(q1 == 1, c1, tl.where(q1 == 2, c2, c3))
                )
                qv2 = tl.where(
                    q2 == 0, c0, tl.where(q2 == 1, c1, tl.where(q2 == 2, c2, c3))
                )
                qv3 = tl.where(
                    q3 == 0, c0, tl.where(q3 == 1, c1, tl.where(q3 == 2, c2, c3))
                )
                k_num = tl.sum(x0 * qv0 + x1 * qv1 + x2 * qv2 + x3 * qv3, axis=0)
                if USE_PROJ_EXACT:
                    k_sc = tl.where(k_num > 1e-12, x_sq / (k_num + 1e-12), 0.0)
                else:
                    k_den = (
                        tl.sum(qv0 * qv0 + qv1 * qv1 + qv2 * qv2 + qv3 * qv3, axis=0)
                        + 1e-12
                    )
                    k_sc = (k_num / k_den) * INV_ONE_MINUS_DELTA_K
                tl.store(
                    sub_base + K_OFF + t * PACK_D + offs_p,
                    (q0 | (q1 << 2) | (q2 << 4) | (q3 << 6)).to(tl.uint8),
                )
                tl.store(
                    (sub_base + KSC_OFF + t * 2).to(tl.pointer_type(tl.int16)),
                    _pack_sc_gate_i16(k_sc, gk),
                )

                vt = vt_bp
                yv0 = tl.load(vt + offs_p * 4 + 0).to(tl.float32)
                yv1 = tl.load(vt + offs_p * 4 + 1).to(tl.float32)
                yv2 = tl.load(vt + offs_p * 4 + 2).to(tl.float32)
                yv3 = tl.load(vt + offs_p * 4 + 3).to(tl.float32)
                dv0 = yv0 - vm0
                dv1 = yv1 - vm1
                dv2 = yv2 - vm2
                dv3 = yv3 - vm3
                vraw_sq = tl.sum(yv0 * yv0 + yv1 * yv1 + yv2 * yv2 + yv3 * yv3, axis=0)
                vres_sq = tl.sum(dv0 * dv0 + dv1 * dv1 + dv2 * dv2 + dv3 * dv3, axis=0)
                gv = (vres_sq < vraw_sq).to(tl.uint32)
                y0 = tl.where(gv != 0, dv0, yv0)
                y1 = tl.where(gv != 0, dv1, yv1)
                y2 = tl.where(gv != 0, dv2, yv2)
                y3 = tl.where(gv != 0, dv3, yv3)
                y_sq = tl.where(gv != 0, vres_sq, vraw_sq)
                inv_vrms = 1.0 / tl.sqrt(y_sq / HEAD_DIM + 1e-12)
                vz0 = y0 * inv_vrms
                vz1 = y1 * inv_vrms
                vz2 = y2 * inv_vrms
                vz3 = y3 * inv_vrms
                vq0 = (
                    (vz0 >= t0).to(tl.uint32)
                    + (vz0 >= t1).to(tl.uint32)
                    + (vz0 >= t2).to(tl.uint32)
                )
                vq1 = (
                    (vz1 >= t0).to(tl.uint32)
                    + (vz1 >= t1).to(tl.uint32)
                    + (vz1 >= t2).to(tl.uint32)
                )
                vq2 = (
                    (vz2 >= t0).to(tl.uint32)
                    + (vz2 >= t1).to(tl.uint32)
                    + (vz2 >= t2).to(tl.uint32)
                )
                vq3 = (
                    (vz3 >= t0).to(tl.uint32)
                    + (vz3 >= t1).to(tl.uint32)
                    + (vz3 >= t2).to(tl.uint32)
                )
                vv0 = tl.where(
                    vq0 == 0, c0, tl.where(vq0 == 1, c1, tl.where(vq0 == 2, c2, c3))
                )
                vv1 = tl.where(
                    vq1 == 0, c0, tl.where(vq1 == 1, c1, tl.where(vq1 == 2, c2, c3))
                )
                vv2 = tl.where(
                    vq2 == 0, c0, tl.where(vq2 == 1, c1, tl.where(vq2 == 2, c2, c3))
                )
                vv3 = tl.where(
                    vq3 == 0, c0, tl.where(vq3 == 1, c1, tl.where(vq3 == 2, c2, c3))
                )
                v_num = tl.sum(y0 * vv0 + y1 * vv1 + y2 * vv2 + y3 * vv3, axis=0)
                if V_USE_PROJ_EXACT:
                    v_sc = tl.where(v_num > 1e-12, y_sq / (v_num + 1e-12), 0.0)
                else:
                    v_den = (
                        tl.sum(vv0 * vv0 + vv1 * vv1 + vv2 * vv2 + vv3 * vv3, axis=0)
                        + 1e-12
                    )
                    v_sc = (v_num / v_den) * INV_ONE_MINUS_DELTA_V
                tl.store(
                    sub_base + V_OFF + t * PACK_D + offs_p,
                    (vq0 | (vq1 << 2) | (vq2 << 4) | (vq3 << 6)).to(tl.uint8),
                )
                tl.store(
                    (sub_base + VSC_OFF + t * 2).to(tl.pointer_type(tl.int16)),
                    _pack_sc_gate_i16(v_sc, gv),
                )

    @triton.jit
    def _manifold_tail_flush_4b_kernel(
        block_table_ptr,
        seq_lens_ptr,
        tail_slot_ids_ptr,
        tail_k_ptr,
        tail_v_ptr,
        tail_owner_blk_ptr,
        tail_valid_sub_ptr,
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
        TAIL_SLOTS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        INV_ONE_MINUS_DELTA_K: tl.constexpr,
        INV_ONE_MINUS_DELTA_V: tl.constexpr,
        HAS_SLOT_IDS: tl.constexpr,
        IS_PARTIAL: tl.constexpr = False,
        HAS_PAGED_TAIL: tl.constexpr = False,
        HAS_BP_TAIL: tl.constexpr = False,
        TOKS_PER_BLK: tl.constexpr = 1,
        STRIDE_TBT: tl.constexpr = 8,
        HK_CONST: tl.constexpr = 1,
    ):
        """Graph-safe online DC-centered 4-bit flush (full 64-tok or partial)."""
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        if HAS_BP_TAIL:
            seq_len = tl.load(seq_lens_ptr + pid_b)
            if seq_len <= 0 or (seq_len & 63) != 0:
                return
            if tl.load(tail_v_ptr + pid_b * STRIDE_TBT) <= 0:
                return
            pos_last = seq_len - 1
            sub_idx = pos_last // 64
            blk_idx = pos_last // BLOCK_SIZE
            sub_in_blk = (pos_last - blk_idx * BLOCK_SIZE) // 64
            phys_blk_i32 = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx)
            t_slot = tl.zeros((), dtype=tl.int64)
            valid_len = 64
        else:
            if IS_PARTIAL:
                row_ptr = block_table_ptr + pid_b * 5
                t_slot_i32 = tl.load(row_ptr + 0)
                phys_blk_i32 = tl.load(row_ptr + 1)
                sub_in_blk = tl.load(row_ptr + 2)
                sub_idx = tl.load(row_ptr + 3)
                valid_len = tl.load(row_ptr + 4)
                if valid_len <= 0 or t_slot_i32 < 0 or t_slot_i32 >= TAIL_SLOTS:
                    return
                t_slot = t_slot_i32.to(tl.int64)
            else:
                seq_len = tl.load(seq_lens_ptr + pid_b)
                if seq_len <= 0 or (seq_len & 63) != 0:
                    return
                pos_last = seq_len - 1
                sub_idx = pos_last // 64
                blk_idx = pos_last // BLOCK_SIZE
                sub_in_blk = (pos_last - blk_idx * BLOCK_SIZE) // 64
                phys_blk_i32 = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx)
                if HAS_SLOT_IDS:
                    t_slot_i32 = tl.load(tail_slot_ids_ptr + pid_b)
                    if t_slot_i32 < 0 or t_slot_i32 >= TAIL_SLOTS:
                        return
                    t_slot = t_slot_i32.to(tl.int64)
                else:
                    t_slot = (phys_blk_i32 % TAIL_SLOTS).to(tl.int64)
                valid_len = 64
            if tl.load(tail_owner_blk_ptr + t_slot) != phys_blk_i32:
                return
            if tl.load(tail_valid_sub_ptr + t_slot) != sub_idx:
                return

        phys_blk = phys_blk_i32.to(tl.int64)
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )

        PACK_D: tl.constexpr = HEAD_DIM // 2
        offs_p = tl.arange(0, PACK_D)
        if not HAS_BP_TAIL:
            if HAS_PAGED_TAIL:
                tk_base_ptr = (
                    tl.load(tail_k_ptr + (t_slot >> 3)).to(tl.pointer_type(tl.bfloat16))
                    + (t_slot & 7) * stride_ts
                    + pid_h * stride_th
                )
                tv_base_ptr = (
                    tl.load(tail_v_ptr + (t_slot >> 3)).to(tl.pointer_type(tl.bfloat16))
                    + (t_slot & 7) * stride_ts
                    + pid_h * stride_th
                )
            else:
                tk_base_ptr = tail_k_ptr + t_slot * stride_ts + pid_h * stride_th
                tv_base_ptr = tail_v_ptr + t_slot * stride_ts + pid_h * stride_th
        is_sub0 = sub_idx == 0
        c0_cnt = tl.where(is_sub0, 4, 0)
        cnt = valid_len - c0_cnt
        inv_cnt = tl.where(cnt > 0, 1.0 / tl.maximum(cnt, 1).to(tl.float32), 0.0)

        ks0 = tl.zeros((PACK_D,), dtype=tl.float32)
        ks1 = tl.zeros((PACK_D,), dtype=tl.float32)
        vs0 = tl.zeros((PACK_D,), dtype=tl.float32)
        vs1 = tl.zeros((PACK_D,), dtype=tl.float32)
        for t in range(0, 64):
            if ((not is_sub0) or (t >= 4)) and ((not IS_PARTIAL) or (t < valid_len)):
                if HAS_BP_TAIL:
                    tb_i = t // TOKS_PER_BLK
                    tb_off = t - tb_i * TOKS_PER_BLK
                    t_phys = tl.load(tail_v_ptr + pid_b * STRIDE_TBT + tb_i).to(
                        tl.int64
                    )
                    kt = (
                        tail_k_ptr
                        + t_phys * stride_ts
                        + tb_off * stride_tt
                        + pid_h * stride_th
                    )
                    vt = kt + HK_CONST * HEAD_DIM
                else:
                    kt = tk_base_ptr + t * stride_tt
                    vt = tv_base_ptr + t * stride_tt
                ks0 += tl.load(kt + offs_p * 2 + 0).to(tl.float32)
                ks1 += tl.load(kt + offs_p * 2 + 1).to(tl.float32)
                vs0 += tl.load(vt + offs_p * 2 + 0).to(tl.float32)
                vs1 += tl.load(vt + offs_p * 2 + 1).to(tl.float32)
        km0_f16 = tl.maximum(tl.minimum(ks0 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        km1_f16 = tl.maximum(tl.minimum(ks1 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        vm0_f16 = tl.maximum(tl.minimum(vs0 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        vm1_f16 = tl.maximum(tl.minimum(vs1 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        kmu_p = (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))
        vmu_p = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
        tl.store(kmu_p + offs_p * 2 + 0, km0_f16)
        tl.store(kmu_p + offs_p * 2 + 1, km1_f16)
        tl.store(vmu_p + offs_p * 2 + 0, vm0_f16)
        tl.store(vmu_p + offs_p * 2 + 1, vm1_f16)
        km0 = km0_f16.to(tl.float32)
        km1 = km1_f16.to(tl.float32)
        vm0 = vm0_f16.to(tl.float32)
        vm1 = vm1_f16.to(tl.float32)

        for t in range(0, 64):
            if (not IS_PARTIAL) or (t < valid_len):
                if HAS_BP_TAIL:
                    tb_i = t // TOKS_PER_BLK
                    tb_off = t - tb_i * TOKS_PER_BLK
                    t_phys = tl.load(tail_v_ptr + pid_b * STRIDE_TBT + tb_i).to(
                        tl.int64
                    )
                    kt = (
                        tail_k_ptr
                        + t_phys * stride_ts
                        + tb_off * stride_tt
                        + pid_h * stride_th
                    )
                    vt_bp = kt + HK_CONST * HEAD_DIM
                else:
                    kt = tk_base_ptr + t * stride_tt
                    vt_bp = tv_base_ptr + t * stride_tt
                xk0 = tl.load(kt + offs_p * 2 + 0).to(tl.float32)
                xk1 = tl.load(kt + offs_p * 2 + 1).to(tl.float32)
                dk0 = xk0 - km0
                dk1 = xk1 - km1
                raw_sq = tl.sum(xk0 * xk0 + xk1 * xk1, axis=0)
                res_sq = tl.sum(dk0 * dk0 + dk1 * dk1, axis=0)
                gk = (res_sq < raw_sq).to(tl.uint32)
                x0 = tl.where(gk != 0, dk0, xk0)
                x1 = tl.where(gk != 0, dk1, xk1)
                x_sq = tl.where(gk != 0, res_sq, raw_sq)
                inv_rms = 1.0 / tl.sqrt(x_sq / HEAD_DIM + 1e-12)
                q0 = _bsearch_4b(x0 * inv_rms, thr_ptr)
                q1 = _bsearch_4b(x1 * inv_rms, thr_ptr)
                qv0 = tl.load(cb_ptr + q0)
                qv1 = tl.load(cb_ptr + q1)
                k_num = tl.sum(x0 * qv0 + x1 * qv1, axis=0)
                if USE_PROJ_EXACT:
                    k_sc = tl.where(k_num > 1e-12, x_sq / (k_num + 1e-12), 0.0)
                else:
                    k_den = tl.sum(qv0 * qv0 + qv1 * qv1, axis=0) + 1e-12
                    k_sc = (k_num / k_den) * INV_ONE_MINUS_DELTA_K
                tl.store(
                    sub_base + K_OFF + t * PACK_D + offs_p,
                    (q0 | (q1 << 4)).to(tl.uint8),
                )
                tl.store(
                    (sub_base + KSC_OFF + t * 2).to(tl.pointer_type(tl.int16)),
                    _pack_sc_gate_i16(k_sc, gk),
                )

                vt = vt_bp
                yv0 = tl.load(vt + offs_p * 2 + 0).to(tl.float32)
                yv1 = tl.load(vt + offs_p * 2 + 1).to(tl.float32)
                dv0 = yv0 - vm0
                dv1 = yv1 - vm1
                vraw_sq = tl.sum(yv0 * yv0 + yv1 * yv1, axis=0)
                vres_sq = tl.sum(dv0 * dv0 + dv1 * dv1, axis=0)
                gv = (vres_sq < vraw_sq).to(tl.uint32)
                y0 = tl.where(gv != 0, dv0, yv0)
                y1 = tl.where(gv != 0, dv1, yv1)
                y_sq = tl.where(gv != 0, vres_sq, vraw_sq)
                inv_vrms = 1.0 / tl.sqrt(y_sq / HEAD_DIM + 1e-12)
                vq0 = _bsearch_4b(y0 * inv_vrms, thr_ptr)
                vq1 = _bsearch_4b(y1 * inv_vrms, thr_ptr)
                vv0 = tl.load(cb_ptr + vq0)
                vv1 = tl.load(cb_ptr + vq1)
                v_num = tl.sum(y0 * vv0 + y1 * vv1, axis=0)
                if V_USE_PROJ_EXACT:
                    v_sc = tl.where(v_num > 1e-12, y_sq / (v_num + 1e-12), 0.0)
                else:
                    v_den = tl.sum(vv0 * vv0 + vv1 * vv1, axis=0) + 1e-12
                    v_sc = (v_num / v_den) * INV_ONE_MINUS_DELTA_V
                tl.store(
                    sub_base + V_OFF + t * PACK_D + offs_p,
                    (vq0 | (vq1 << 4)).to(tl.uint8),
                )
                tl.store(
                    (sub_base + VSC_OFF + t * 2).to(tl.pointer_type(tl.int16)),
                    _pack_sc_gate_i16(v_sc, gv),
                )

    @triton.jit
    def _manifold_tail_flush_5b_kernel(
        block_table_ptr,
        seq_lens_ptr,
        tail_slot_ids_ptr,
        tail_k_ptr,
        tail_v_ptr,
        tail_owner_blk_ptr,
        tail_valid_sub_ptr,
        kv_sub_ptr,
        cb_pos_ptr,
        thr_pos_ptr,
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
        TAIL_SLOTS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        INV_ONE_MINUS_DELTA_K: tl.constexpr,
        INV_ONE_MINUS_DELTA_V: tl.constexpr,
        HAS_SLOT_IDS: tl.constexpr,
        IS_PARTIAL: tl.constexpr = False,
        HAS_PAGED_TAIL: tl.constexpr = False,
        HAS_BP_TAIL: tl.constexpr = False,
        TOKS_PER_BLK: tl.constexpr = 1,
        STRIDE_TBT: tl.constexpr = 8,
        HK_CONST: tl.constexpr = 1,
    ):
        """Graph-safe online DC-centered 4+1 5-bit flush (full 64-tok or partial
        eviction)."""
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        if HAS_BP_TAIL:
            seq_len = tl.load(seq_lens_ptr + pid_b)
            if seq_len <= 0 or (seq_len & 63) != 0:
                return
            if tl.load(tail_v_ptr + pid_b * STRIDE_TBT) <= 0:
                return
            pos_last = seq_len - 1
            sub_idx = pos_last // 64
            blk_idx = pos_last // BLOCK_SIZE
            sub_in_blk = (pos_last - blk_idx * BLOCK_SIZE) // 64
            phys_blk_i32 = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx)
            t_slot = tl.zeros((), dtype=tl.int64)
            valid_len = 64
        else:
            if IS_PARTIAL:
                row_ptr = block_table_ptr + pid_b * 5
                t_slot_i32 = tl.load(row_ptr + 0)
                phys_blk_i32 = tl.load(row_ptr + 1)
                sub_in_blk = tl.load(row_ptr + 2)
                sub_idx = tl.load(row_ptr + 3)
                valid_len = tl.load(row_ptr + 4)
                if valid_len <= 0 or t_slot_i32 < 0 or t_slot_i32 >= TAIL_SLOTS:
                    return
                t_slot = t_slot_i32.to(tl.int64)
            else:
                seq_len = tl.load(seq_lens_ptr + pid_b)
                if seq_len <= 0 or (seq_len & 63) != 0:
                    return
                pos_last = seq_len - 1
                sub_idx = pos_last // 64
                blk_idx = pos_last // BLOCK_SIZE
                sub_in_blk = (pos_last - blk_idx * BLOCK_SIZE) // 64
                phys_blk_i32 = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx)
                if HAS_SLOT_IDS:
                    t_slot_i32 = tl.load(tail_slot_ids_ptr + pid_b)
                    if t_slot_i32 < 0 or t_slot_i32 >= TAIL_SLOTS:
                        return
                    t_slot = t_slot_i32.to(tl.int64)
                else:
                    t_slot = (phys_blk_i32 % TAIL_SLOTS).to(tl.int64)
                valid_len = 64
            if tl.load(tail_owner_blk_ptr + t_slot) != phys_blk_i32:
                return
            if tl.load(tail_valid_sub_ptr + t_slot) != sub_idx:
                return

        phys_blk = phys_blk_i32.to(tl.int64)
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )

        N_GRP: tl.constexpr = HEAD_DIM // 8
        HALF_D: tl.constexpr = HEAD_DIM // 2
        PACK_D: tl.constexpr = (HEAD_DIM * 5) // 8
        g = tl.arange(0, N_GRP)
        if not HAS_BP_TAIL:
            if HAS_PAGED_TAIL:
                tk_base_ptr = (
                    tl.load(tail_k_ptr + (t_slot >> 3)).to(tl.pointer_type(tl.bfloat16))
                    + (t_slot & 7) * stride_ts
                    + pid_h * stride_th
                )
                tv_base_ptr = (
                    tl.load(tail_v_ptr + (t_slot >> 3)).to(tl.pointer_type(tl.bfloat16))
                    + (t_slot & 7) * stride_ts
                    + pid_h * stride_th
                )
            else:
                tk_base_ptr = tail_k_ptr + t_slot * stride_ts + pid_h * stride_th
                tv_base_ptr = tail_v_ptr + t_slot * stride_ts + pid_h * stride_th
        is_sub0 = sub_idx == 0
        c0_cnt = tl.where(is_sub0, 4, 0)
        cnt = valid_len - c0_cnt
        inv_cnt = tl.where(cnt > 0, 1.0 / tl.maximum(cnt, 1).to(tl.float32), 0.0)

        ks0 = tl.zeros((N_GRP,), dtype=tl.float32)
        ks1 = tl.zeros((N_GRP,), dtype=tl.float32)
        ks2 = tl.zeros((N_GRP,), dtype=tl.float32)
        ks3 = tl.zeros((N_GRP,), dtype=tl.float32)
        ks4 = tl.zeros((N_GRP,), dtype=tl.float32)
        ks5 = tl.zeros((N_GRP,), dtype=tl.float32)
        ks6 = tl.zeros((N_GRP,), dtype=tl.float32)
        ks7 = tl.zeros((N_GRP,), dtype=tl.float32)
        vs0 = tl.zeros((N_GRP,), dtype=tl.float32)
        vs1 = tl.zeros((N_GRP,), dtype=tl.float32)
        vs2 = tl.zeros((N_GRP,), dtype=tl.float32)
        vs3 = tl.zeros((N_GRP,), dtype=tl.float32)
        vs4 = tl.zeros((N_GRP,), dtype=tl.float32)
        vs5 = tl.zeros((N_GRP,), dtype=tl.float32)
        vs6 = tl.zeros((N_GRP,), dtype=tl.float32)
        vs7 = tl.zeros((N_GRP,), dtype=tl.float32)
        for t in range(0, 64):
            if ((not is_sub0) or (t >= 4)) and ((not IS_PARTIAL) or (t < valid_len)):
                if HAS_BP_TAIL:
                    tb_i = t // TOKS_PER_BLK
                    tb_off = t - tb_i * TOKS_PER_BLK
                    t_phys = tl.load(tail_v_ptr + pid_b * STRIDE_TBT + tb_i).to(
                        tl.int64
                    )
                    kt = (
                        tail_k_ptr
                        + t_phys * stride_ts
                        + tb_off * stride_tt
                        + pid_h * stride_th
                    )
                    vt = kt + HK_CONST * HEAD_DIM
                else:
                    kt = tk_base_ptr + t * stride_tt
                    vt = tv_base_ptr + t * stride_tt
                ks0 += tl.load(kt + g * 8 + 0).to(tl.float32)
                ks1 += tl.load(kt + g * 8 + 1).to(tl.float32)
                ks2 += tl.load(kt + g * 8 + 2).to(tl.float32)
                ks3 += tl.load(kt + g * 8 + 3).to(tl.float32)
                ks4 += tl.load(kt + g * 8 + 4).to(tl.float32)
                ks5 += tl.load(kt + g * 8 + 5).to(tl.float32)
                ks6 += tl.load(kt + g * 8 + 6).to(tl.float32)
                ks7 += tl.load(kt + g * 8 + 7).to(tl.float32)
                vs0 += tl.load(vt + g * 8 + 0).to(tl.float32)
                vs1 += tl.load(vt + g * 8 + 1).to(tl.float32)
                vs2 += tl.load(vt + g * 8 + 2).to(tl.float32)
                vs3 += tl.load(vt + g * 8 + 3).to(tl.float32)
                vs4 += tl.load(vt + g * 8 + 4).to(tl.float32)
                vs5 += tl.load(vt + g * 8 + 5).to(tl.float32)
                vs6 += tl.load(vt + g * 8 + 6).to(tl.float32)
                vs7 += tl.load(vt + g * 8 + 7).to(tl.float32)

        km0_f16 = tl.maximum(tl.minimum(ks0 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        km1_f16 = tl.maximum(tl.minimum(ks1 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        km2_f16 = tl.maximum(tl.minimum(ks2 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        km3_f16 = tl.maximum(tl.minimum(ks3 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        km4_f16 = tl.maximum(tl.minimum(ks4 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        km5_f16 = tl.maximum(tl.minimum(ks5 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        km6_f16 = tl.maximum(tl.minimum(ks6 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        km7_f16 = tl.maximum(tl.minimum(ks7 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        vm0_f16 = tl.maximum(tl.minimum(vs0 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        vm1_f16 = tl.maximum(tl.minimum(vs1 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        vm2_f16 = tl.maximum(tl.minimum(vs2 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        vm3_f16 = tl.maximum(tl.minimum(vs3 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        vm4_f16 = tl.maximum(tl.minimum(vs4 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        vm5_f16 = tl.maximum(tl.minimum(vs5 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        vm6_f16 = tl.maximum(tl.minimum(vs6 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )
        vm7_f16 = tl.maximum(tl.minimum(vs7 * inv_cnt, 65504.0), -65504.0).to(
            tl.float16
        )

        kmu_p = (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))
        vmu_p = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
        tl.store(kmu_p + g * 8 + 0, km0_f16)
        tl.store(kmu_p + g * 8 + 1, km1_f16)
        tl.store(kmu_p + g * 8 + 2, km2_f16)
        tl.store(kmu_p + g * 8 + 3, km3_f16)
        tl.store(kmu_p + g * 8 + 4, km4_f16)
        tl.store(kmu_p + g * 8 + 5, km5_f16)
        tl.store(kmu_p + g * 8 + 6, km6_f16)
        tl.store(kmu_p + g * 8 + 7, km7_f16)
        tl.store(vmu_p + g * 8 + 0, vm0_f16)
        tl.store(vmu_p + g * 8 + 1, vm1_f16)
        tl.store(vmu_p + g * 8 + 2, vm2_f16)
        tl.store(vmu_p + g * 8 + 3, vm3_f16)
        tl.store(vmu_p + g * 8 + 4, vm4_f16)
        tl.store(vmu_p + g * 8 + 5, vm5_f16)
        tl.store(vmu_p + g * 8 + 6, vm6_f16)
        tl.store(vmu_p + g * 8 + 7, vm7_f16)

        km0 = km0_f16.to(tl.float32)
        km1 = km1_f16.to(tl.float32)
        km2 = km2_f16.to(tl.float32)
        km3 = km3_f16.to(tl.float32)
        km4 = km4_f16.to(tl.float32)
        km5 = km5_f16.to(tl.float32)
        km6 = km6_f16.to(tl.float32)
        km7 = km7_f16.to(tl.float32)
        vm0 = vm0_f16.to(tl.float32)
        vm1 = vm1_f16.to(tl.float32)
        vm2 = vm2_f16.to(tl.float32)
        vm3 = vm3_f16.to(tl.float32)
        vm4 = vm4_f16.to(tl.float32)
        vm5 = vm5_f16.to(tl.float32)
        vm6 = vm6_f16.to(tl.float32)
        vm7 = vm7_f16.to(tl.float32)

        for t in range(0, 64):
            if (not IS_PARTIAL) or (t < valid_len):
                if HAS_BP_TAIL:
                    tb_i = t // TOKS_PER_BLK
                    tb_off = t - tb_i * TOKS_PER_BLK
                    t_phys = tl.load(tail_v_ptr + pid_b * STRIDE_TBT + tb_i).to(
                        tl.int64
                    )
                    kt = (
                        tail_k_ptr
                        + t_phys * stride_ts
                        + tb_off * stride_tt
                        + pid_h * stride_th
                    )
                    vt_bp = kt + HK_CONST * HEAD_DIM
                else:
                    kt = tk_base_ptr + t * stride_tt
                    vt_bp = tv_base_ptr + t * stride_tt
                r0 = tl.load(kt + g * 8 + 0).to(tl.float32)
                r1 = tl.load(kt + g * 8 + 1).to(tl.float32)
                r2 = tl.load(kt + g * 8 + 2).to(tl.float32)
                r3 = tl.load(kt + g * 8 + 3).to(tl.float32)
                r4 = tl.load(kt + g * 8 + 4).to(tl.float32)
                r5 = tl.load(kt + g * 8 + 5).to(tl.float32)
                r6 = tl.load(kt + g * 8 + 6).to(tl.float32)
                r7 = tl.load(kt + g * 8 + 7).to(tl.float32)
                d0 = r0 - km0
                d1 = r1 - km1
                d2 = r2 - km2
                d3 = r3 - km3
                d4 = r4 - km4
                d5 = r5 - km5
                d6 = r6 - km6
                d7 = r7 - km7
                raw_sq = tl.sum(
                    r0 * r0
                    + r1 * r1
                    + r2 * r2
                    + r3 * r3
                    + r4 * r4
                    + r5 * r5
                    + r6 * r6
                    + r7 * r7,
                    axis=0,
                )
                res_sq = tl.sum(
                    d0 * d0
                    + d1 * d1
                    + d2 * d2
                    + d3 * d3
                    + d4 * d4
                    + d5 * d5
                    + d6 * d6
                    + d7 * d7,
                    axis=0,
                )
                gk = (res_sq < raw_sq).to(tl.uint32)
                x0 = tl.where(gk != 0, d0, r0)
                x1 = tl.where(gk != 0, d1, r1)
                x2 = tl.where(gk != 0, d2, r2)
                x3 = tl.where(gk != 0, d3, r3)
                x4 = tl.where(gk != 0, d4, r4)
                x5 = tl.where(gk != 0, d5, r5)
                x6 = tl.where(gk != 0, d6, r6)
                x7 = tl.where(gk != 0, d7, r7)
                x_sq = tl.where(gk != 0, res_sq, raw_sq)
                inv_rms = 1.0 / tl.sqrt(x_sq / HEAD_DIM + 1e-12)
                s0 = (x0 < 0.0).to(tl.uint32)
                m0 = _bsearch_4b(tl.abs(x0) * inv_rms, thr_pos_ptr)
                s1 = (x1 < 0.0).to(tl.uint32)
                m1 = _bsearch_4b(tl.abs(x1) * inv_rms, thr_pos_ptr)
                s2 = (x2 < 0.0).to(tl.uint32)
                m2 = _bsearch_4b(tl.abs(x2) * inv_rms, thr_pos_ptr)
                s3 = (x3 < 0.0).to(tl.uint32)
                m3 = _bsearch_4b(tl.abs(x3) * inv_rms, thr_pos_ptr)
                s4 = (x4 < 0.0).to(tl.uint32)
                m4 = _bsearch_4b(tl.abs(x4) * inv_rms, thr_pos_ptr)
                s5 = (x5 < 0.0).to(tl.uint32)
                m5 = _bsearch_4b(tl.abs(x5) * inv_rms, thr_pos_ptr)
                s6 = (x6 < 0.0).to(tl.uint32)
                m6 = _bsearch_4b(tl.abs(x6) * inv_rms, thr_pos_ptr)
                s7 = (x7 < 0.0).to(tl.uint32)
                m7 = _bsearch_4b(tl.abs(x7) * inv_rms, thr_pos_ptr)
                q0 = tl.where(
                    s0 != 0, -tl.load(cb_pos_ptr + m0), tl.load(cb_pos_ptr + m0)
                )
                q1 = tl.where(
                    s1 != 0, -tl.load(cb_pos_ptr + m1), tl.load(cb_pos_ptr + m1)
                )
                q2 = tl.where(
                    s2 != 0, -tl.load(cb_pos_ptr + m2), tl.load(cb_pos_ptr + m2)
                )
                q3 = tl.where(
                    s3 != 0, -tl.load(cb_pos_ptr + m3), tl.load(cb_pos_ptr + m3)
                )
                q4 = tl.where(
                    s4 != 0, -tl.load(cb_pos_ptr + m4), tl.load(cb_pos_ptr + m4)
                )
                q5 = tl.where(
                    s5 != 0, -tl.load(cb_pos_ptr + m5), tl.load(cb_pos_ptr + m5)
                )
                q6 = tl.where(
                    s6 != 0, -tl.load(cb_pos_ptr + m6), tl.load(cb_pos_ptr + m6)
                )
                q7 = tl.where(
                    s7 != 0, -tl.load(cb_pos_ptr + m7), tl.load(cb_pos_ptr + m7)
                )
                k_num = tl.sum(
                    x0 * q0
                    + x1 * q1
                    + x2 * q2
                    + x3 * q3
                    + x4 * q4
                    + x5 * q5
                    + x6 * q6
                    + x7 * q7,
                    axis=0,
                )
                if USE_PROJ_EXACT:
                    k_sc = tl.where(k_num > 1e-12, x_sq / (k_num + 1e-12), 0.0)
                else:
                    k_den = (
                        tl.sum(
                            q0 * q0
                            + q1 * q1
                            + q2 * q2
                            + q3 * q3
                            + q4 * q4
                            + q5 * q5
                            + q6 * q6
                            + q7 * q7,
                            axis=0,
                        )
                        + 1e-12
                    )
                    k_sc = (k_num / k_den) * INV_ONE_MINUS_DELTA_K
                k_dst = sub_base + K_OFF + t * PACK_D
                tl.store(k_dst + g * 4 + 0, (m0 | (m1 << 4)).to(tl.uint8))
                tl.store(k_dst + g * 4 + 1, (m2 | (m3 << 4)).to(tl.uint8))
                tl.store(k_dst + g * 4 + 2, (m4 | (m5 << 4)).to(tl.uint8))
                tl.store(k_dst + g * 4 + 3, (m6 | (m7 << 4)).to(tl.uint8))
                tl.store(
                    k_dst + HALF_D + g,
                    (
                        s0
                        | (s1 << 1)
                        | (s2 << 2)
                        | (s3 << 3)
                        | (s4 << 4)
                        | (s5 << 5)
                        | (s6 << 6)
                        | (s7 << 7)
                    ).to(tl.uint8),
                )
                tl.store(
                    (sub_base + KSC_OFF + t * 2).to(tl.pointer_type(tl.int16)),
                    _pack_sc_gate_i16(k_sc, gk),
                )

                vt = vt_bp
                r0 = tl.load(vt + g * 8 + 0).to(tl.float32)
                r1 = tl.load(vt + g * 8 + 1).to(tl.float32)
                r2 = tl.load(vt + g * 8 + 2).to(tl.float32)
                r3 = tl.load(vt + g * 8 + 3).to(tl.float32)
                r4 = tl.load(vt + g * 8 + 4).to(tl.float32)
                r5 = tl.load(vt + g * 8 + 5).to(tl.float32)
                r6 = tl.load(vt + g * 8 + 6).to(tl.float32)
                r7 = tl.load(vt + g * 8 + 7).to(tl.float32)
                d0 = r0 - vm0
                d1 = r1 - vm1
                d2 = r2 - vm2
                d3 = r3 - vm3
                d4 = r4 - vm4
                d5 = r5 - vm5
                d6 = r6 - vm6
                d7 = r7 - vm7
                vraw_sq = tl.sum(
                    r0 * r0
                    + r1 * r1
                    + r2 * r2
                    + r3 * r3
                    + r4 * r4
                    + r5 * r5
                    + r6 * r6
                    + r7 * r7,
                    axis=0,
                )
                vres_sq = tl.sum(
                    d0 * d0
                    + d1 * d1
                    + d2 * d2
                    + d3 * d3
                    + d4 * d4
                    + d5 * d5
                    + d6 * d6
                    + d7 * d7,
                    axis=0,
                )
                gv = (vres_sq < vraw_sq).to(tl.uint32)
                y0 = tl.where(gv != 0, d0, r0)
                y1 = tl.where(gv != 0, d1, r1)
                y2 = tl.where(gv != 0, d2, r2)
                y3 = tl.where(gv != 0, d3, r3)
                y4 = tl.where(gv != 0, d4, r4)
                y5 = tl.where(gv != 0, d5, r5)
                y6 = tl.where(gv != 0, d6, r6)
                y7 = tl.where(gv != 0, d7, r7)
                y_sq = tl.where(gv != 0, vres_sq, vraw_sq)
                inv_vrms = 1.0 / tl.sqrt(y_sq / HEAD_DIM + 1e-12)
                s0 = (y0 < 0.0).to(tl.uint32)
                m0 = _bsearch_4b(tl.abs(y0) * inv_vrms, thr_pos_ptr)
                s1 = (y1 < 0.0).to(tl.uint32)
                m1 = _bsearch_4b(tl.abs(y1) * inv_vrms, thr_pos_ptr)
                s2 = (y2 < 0.0).to(tl.uint32)
                m2 = _bsearch_4b(tl.abs(y2) * inv_vrms, thr_pos_ptr)
                s3 = (y3 < 0.0).to(tl.uint32)
                m3 = _bsearch_4b(tl.abs(y3) * inv_vrms, thr_pos_ptr)
                s4 = (y4 < 0.0).to(tl.uint32)
                m4 = _bsearch_4b(tl.abs(y4) * inv_vrms, thr_pos_ptr)
                s5 = (y5 < 0.0).to(tl.uint32)
                m5 = _bsearch_4b(tl.abs(y5) * inv_vrms, thr_pos_ptr)
                s6 = (y6 < 0.0).to(tl.uint32)
                m6 = _bsearch_4b(tl.abs(y6) * inv_vrms, thr_pos_ptr)
                s7 = (y7 < 0.0).to(tl.uint32)
                m7 = _bsearch_4b(tl.abs(y7) * inv_vrms, thr_pos_ptr)
                q0 = tl.where(
                    s0 != 0, -tl.load(cb_pos_ptr + m0), tl.load(cb_pos_ptr + m0)
                )
                q1 = tl.where(
                    s1 != 0, -tl.load(cb_pos_ptr + m1), tl.load(cb_pos_ptr + m1)
                )
                q2 = tl.where(
                    s2 != 0, -tl.load(cb_pos_ptr + m2), tl.load(cb_pos_ptr + m2)
                )
                q3 = tl.where(
                    s3 != 0, -tl.load(cb_pos_ptr + m3), tl.load(cb_pos_ptr + m3)
                )
                q4 = tl.where(
                    s4 != 0, -tl.load(cb_pos_ptr + m4), tl.load(cb_pos_ptr + m4)
                )
                q5 = tl.where(
                    s5 != 0, -tl.load(cb_pos_ptr + m5), tl.load(cb_pos_ptr + m5)
                )
                q6 = tl.where(
                    s6 != 0, -tl.load(cb_pos_ptr + m6), tl.load(cb_pos_ptr + m6)
                )
                q7 = tl.where(
                    s7 != 0, -tl.load(cb_pos_ptr + m7), tl.load(cb_pos_ptr + m7)
                )
                v_num = tl.sum(
                    y0 * q0
                    + y1 * q1
                    + y2 * q2
                    + y3 * q3
                    + y4 * q4
                    + y5 * q5
                    + y6 * q6
                    + y7 * q7,
                    axis=0,
                )
                if V_USE_PROJ_EXACT:
                    v_sc = tl.where(v_num > 1e-12, y_sq / (v_num + 1e-12), 0.0)
                else:
                    v_den = (
                        tl.sum(
                            q0 * q0
                            + q1 * q1
                            + q2 * q2
                            + q3 * q3
                            + q4 * q4
                            + q5 * q5
                            + q6 * q6
                            + q7 * q7,
                            axis=0,
                        )
                        + 1e-12
                    )
                    v_sc = (v_num / v_den) * INV_ONE_MINUS_DELTA_V
                v_dst = sub_base + V_OFF + t * PACK_D
                tl.store(v_dst + g * 4 + 0, (m0 | (m1 << 4)).to(tl.uint8))
                tl.store(v_dst + g * 4 + 1, (m2 | (m3 << 4)).to(tl.uint8))
                tl.store(v_dst + g * 4 + 2, (m4 | (m5 << 4)).to(tl.uint8))
                tl.store(v_dst + g * 4 + 3, (m6 | (m7 << 4)).to(tl.uint8))
                tl.store(
                    v_dst + HALF_D + g,
                    (
                        s0
                        | (s1 << 1)
                        | (s2 << 2)
                        | (s3 << 3)
                        | (s4 << 4)
                        | (s5 << 5)
                        | (s6 << 6)
                        | (s7 << 7)
                    ).to(tl.uint8),
                )
                tl.store(
                    (sub_base + VSC_OFF + t * 2).to(tl.pointer_type(tl.int16)),
                    _pack_sc_gate_i16(v_sc, gv),
                )


def manifold_tail_update_and_flush(
    key: torch.Tensor,  # (B, Hk, D)
    value: torch.Tensor,  # (B, Hk, D)
    kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, ss) uint8
    block_table: torch.Tensor,  # (B, max_num_blocks) int32
    seq_lens: torch.Tensor,  # (B,) int32
    tail_k: torch.Tensor
    | None,  # (TAIL_SLOTS, 64, Hk, D) bf16 OR uint64 ptrs (None if tail_blk_table)
    tail_v: torch.Tensor | None,
    tail_owner_blk: torch.Tensor | None,
    tail_valid_sub: torch.Tensor | None,
    R_v: torch.Tensor,  # (D, D) fp32
    R_k: torch.Tensor,  # (D, D) fp32
    preset: ManifoldPreset,
    blk_to_sink: torch.Tensor | None = None,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    tail_slot_ids: torch.Tensor | None = None,  # (B,) int32 collision-free slot ids
    tail_blk_table: torch.Tensor
    | None = None,  # (B, K_tail) int32 BlockPool-backed tail blocks
) -> None:
    """Graph-safe decode step update: append rotated BF16 (K, V) to the 64-token tail
    (backed directly by vLLM's BlockPool when `tail_blk_table` is provided) and
    atomically DC-flush complete 64-token sub-blocks into `kv_cache`."""
    B, Hk, D = key.shape
    block_size = kv_cache.shape[1]
    ss = kv_cache.shape[3]
    has_bp_tail = tail_blk_table is not None
    if has_bp_tail:
        k_tail, toks_per_blk = compute_bp_tail_layout(block_size, ss, D)
        has_paged_tail = False
        tail_slots = 1
        if k_tail <= 0 or toks_per_blk <= 0:
            return
    else:
        if (
            tail_k is None
            or tail_v is None
            or tail_owner_blk is None
            or tail_valid_sub is None
        ):
            return
        toks_per_blk = 1
        has_paged_tail = tail_k.ndim == 1 and tail_k.dtype == torch.uint64
        tail_slots = tail_owner_blk.shape[0] if has_paged_tail else tail_k.shape[0]
    if (
        B == 0
        or block_size < TAIL_SUB_BLK
        or dc_subblock_size(block_size) != TAIL_SUB_BLK
        or tail_slots <= 0
    ):
        return
    on_gpu = key.is_cuda or getattr(key, "is_xpu", False)
    if not (
        HAVE_TRITON and on_gpu and (D & (D - 1)) == 0 and preset.k_bits == preset.v_bits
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
    has_slot_ids = (not has_bp_tail) and (tail_slot_ids is not None)
    ts_ptr = (
        tail_slot_ids.to(torch.int32).contiguous()
        if (not has_bp_tail and tail_slot_ids is not None)
        else sl
    )

    has_exact_sinks = (
        blk_to_sink is not None and sink_k is not None and sink_v is not None
    )
    b2s_ptr = blk_to_sink if blk_to_sink is not None and has_exact_sinks else sl
    sk_ptr = sink_k if sink_k is not None and has_exact_sinks else k_rot
    sv_ptr = sink_v if sink_v is not None and has_exact_sinks else v_rot
    if tail_blk_table is not None:
        tk_arg = kv_cache.view(torch.bfloat16)
        tv_arg = tail_blk_table.to(torch.int32).contiguous()
        tob_arg = sl
        tvs_arg = sl
        t_stride_s = (block_size * Hk * ss) // 2
        t_stride_t = 2 * Hk * D
        t_stride_h = D
        stride_tbt = tv_arg.stride(0)
    else:
        assert (
            tail_k is not None
            and tail_v is not None
            and tail_owner_blk is not None
            and tail_valid_sub is not None
        )
        tk_arg = tail_k
        tv_arg = tail_v
        tob_arg = tail_owner_blk
        tvs_arg = tail_valid_sub
        t_stride_s = (64 * Hk * D) if has_paged_tail else tail_k.stride(0)
        t_stride_t = (Hk * D) if has_paged_tail else tail_k.stride(1)
        t_stride_h = D if has_paged_tail else tail_k.stride(2)
        stride_tbt = 8

    _manifold_tail_append_kernel[(B, Hk)](
        k_rot,
        v_rot,
        bt,
        sl,
        ts_ptr,
        b2s_ptr,
        sk_ptr,
        sv_ptr,
        tk_arg,
        tv_arg,
        tob_arg,
        tvs_arg,
        k_rot.stride(0),
        k_rot.stride(1),
        v_rot.stride(0),
        v_rot.stride(1),
        bt.stride(0),
        sk_ptr.stride(0) if has_exact_sinks else 0,
        sk_ptr.stride(1) if has_exact_sinks else 0,
        sk_ptr.stride(2) if has_exact_sinks else 0,
        t_stride_s,
        t_stride_t,
        t_stride_h,
        BLOCK_SIZE=block_size,
        TAIL_SLOTS=tail_slots,
        HEAD_DIM=D,
        HAS_EXACT_SINKS=has_exact_sinks,
        HAS_SLOT_IDS=has_slot_ids,
        HAS_PAGED_TAIL=has_paged_tail,
        HAS_BP_TAIL=has_bp_tail,
        TOKS_PER_BLK=toks_per_blk,
        STRIDE_TBT=stride_tbt,
        HK_CONST=Hk,
    )

    kv_sub4d = as_planar_subblocks(kv_cache, TAIL_SUB_BLK)
    layout = subblock_layout(D, preset, sub_blk=TAIL_SUB_BLK)
    if preset.k_bits == 2:
        cb, thr = get_lloyd_max_codebook(2, key.device)
        f_kern = _manifold_tail_flush_2b_kernel
    elif preset.k_bits == 4:
        cb, thr = get_lloyd_max_codebook(4, key.device)
        f_kern = _manifold_tail_flush_4b_kernel
    else:
        cb, thr = get_lloyd_max_5b_pos(key.device)
        f_kern = _manifold_tail_flush_5b_kernel

    f_kern[(B, Hk)](
        bt,
        sl,
        ts_ptr,
        tk_arg,
        tv_arg,
        tob_arg,
        tvs_arg,
        kv_sub4d,
        cb,
        thr,
        bt.stride(0),
        t_stride_s,
        t_stride_t,
        t_stride_h,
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
        TAIL_SLOTS=tail_slots,
        HEAD_DIM=D,
        USE_PROJ_EXACT=preset.use_proj_exact,
        V_USE_PROJ_EXACT=preset.v_use_proj_exact,
        INV_ONE_MINUS_DELTA_K=(1.0 / (1.0 - LM_DELTA[preset.k_bits]))
        if preset.k_unbiased
        else 1.0,
        INV_ONE_MINUS_DELTA_V=(1.0 / (1.0 - LM_DELTA[preset.v_bits]))
        if preset.v_unbiased
        else 1.0,
        HAS_SLOT_IDS=has_slot_ids,
        HAS_PAGED_TAIL=has_paged_tail,
        HAS_BP_TAIL=has_bp_tail,
        TOKS_PER_BLK=toks_per_blk,
        STRIDE_TBT=stride_tbt,
        HK_CONST=Hk,
    )


def manifold_tail_flush_subblock(
    kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, ss) uint8
    block_table_row: torch.Tensor,  # (max_num_blocks,) int32
    completed_seq_len: int,  # multiple of 64
    tail_k: torch.Tensor | None,
    tail_v: torch.Tensor | None,
    tail_owner_blk: torch.Tensor | None,
    tail_valid_sub: torch.Tensor | None,
    preset: ManifoldPreset,
    tail_slot_id: int | None = None,
    head_dim: int | None = None,
    tail_blk_row: torch.Tensor | None = None,
) -> None:
    """Flush a single completed 64-token tail sub-block (continuation prefill)."""
    block_size, Hk, ss = kv_cache.shape[1], kv_cache.shape[2], kv_cache.shape[3]
    has_bp_tail = tail_blk_row is not None
    if tail_blk_row is not None:
        if head_dim is None:
            return
        D = int(head_dim)
        k_tail, toks_per_blk = compute_bp_tail_layout(block_size, ss, D)
        has_paged_tail = False
        tail_slots = 1
        if k_tail <= 0 or toks_per_blk <= 0:
            return
    else:
        if (
            tail_k is None
            or tail_v is None
            or tail_owner_blk is None
            or tail_valid_sub is None
        ):
            return
        toks_per_blk = 1
        has_paged_tail = tail_k.ndim == 1 and tail_k.dtype == torch.uint64
        D = int(head_dim) if head_dim is not None else tail_k.shape[3]
        tail_slots = tail_owner_blk.shape[0] if has_paged_tail else tail_k.shape[0]
    if (
        completed_seq_len <= 0
        or (completed_seq_len & 63) != 0
        or block_size < TAIL_SUB_BLK
        or dc_subblock_size(block_size) != TAIL_SUB_BLK
        or not HAVE_TRITON
        or not (kv_cache.is_cuda or getattr(kv_cache, "is_xpu", False))
        or (D & (D - 1)) != 0
        or preset.k_bits != preset.v_bits
        or tail_slots <= 0
    ):
        return
    kv_sub4d = as_planar_subblocks(kv_cache, TAIL_SUB_BLK)
    layout = subblock_layout(D, preset, sub_blk=TAIL_SUB_BLK)
    if preset.k_bits == 2:
        cb, thr = get_lloyd_max_codebook(2, kv_cache.device)
        f_kern = _manifold_tail_flush_2b_kernel
    elif preset.k_bits == 4:
        cb, thr = get_lloyd_max_codebook(4, kv_cache.device)
        f_kern = _manifold_tail_flush_4b_kernel
    else:
        cb, thr = get_lloyd_max_5b_pos(kv_cache.device)
        f_kern = _manifold_tail_flush_5b_kernel
    bt = block_table_row.unsqueeze(0).to(torch.int32).contiguous()
    sl = torch.tensor([completed_seq_len], device=kv_cache.device, dtype=torch.int32)
    has_slot_ids = (not has_bp_tail) and (tail_slot_id is not None)
    ts_ptr = (
        torch.tensor([int(tail_slot_id)], device=kv_cache.device, dtype=torch.int32)
        if (not has_bp_tail and tail_slot_id is not None)
        else sl
    )
    if tail_blk_row is not None:
        tk_arg = kv_cache.view(torch.bfloat16)
        tv_arg = tail_blk_row.unsqueeze(0).to(torch.int32).contiguous()
        tob_arg = sl
        tvs_arg = sl
        t_stride_s = (block_size * Hk * ss) // 2
        t_stride_t = 2 * Hk * D
        t_stride_h = D
        stride_tbt = tv_arg.stride(0)
    else:
        assert (
            tail_k is not None
            and tail_v is not None
            and tail_owner_blk is not None
            and tail_valid_sub is not None
        )
        tk_arg = tail_k
        tv_arg = tail_v
        tob_arg = tail_owner_blk
        tvs_arg = tail_valid_sub
        t_stride_s = (64 * Hk * D) if has_paged_tail else tail_k.stride(0)
        t_stride_t = (Hk * D) if has_paged_tail else tail_k.stride(1)
        t_stride_h = D if has_paged_tail else tail_k.stride(2)
        stride_tbt = 8
    f_kern[(1, Hk)](
        bt,
        sl,
        ts_ptr,
        tk_arg,
        tv_arg,
        tob_arg,
        tvs_arg,
        kv_sub4d,
        cb,
        thr,
        bt.stride(0),
        t_stride_s,
        t_stride_t,
        t_stride_h,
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
        TAIL_SLOTS=tail_slots,
        HEAD_DIM=D,
        USE_PROJ_EXACT=preset.use_proj_exact,
        V_USE_PROJ_EXACT=preset.v_use_proj_exact,
        INV_ONE_MINUS_DELTA_K=(1.0 / (1.0 - LM_DELTA[preset.k_bits]))
        if preset.k_unbiased
        else 1.0,
        INV_ONE_MINUS_DELTA_V=(1.0 / (1.0 - LM_DELTA[preset.v_bits]))
        if preset.v_unbiased
        else 1.0,
        HAS_SLOT_IDS=has_slot_ids,
        HAS_PAGED_TAIL=has_paged_tail,
        HAS_BP_TAIL=has_bp_tail,
        TOKS_PER_BLK=toks_per_blk,
        STRIDE_TBT=stride_tbt,
        HK_CONST=Hk,
    )


def manifold_tail_flush_evicted(
    kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, ss) uint8
    # (M, 5) int32: [slot, phys_blk, sub_in_blk, sub_idx, valid_len]
    evict_meta: torch.Tensor,
    tail_k: torch.Tensor,  # (TAIL_SLOTS, 64, Hk, D) bf16 OR (MAX_CHUNKS,) uint64 ptrs
    tail_v: torch.Tensor,  # (TAIL_SLOTS, 64, Hk, D) bf16 OR (MAX_CHUNKS,) uint64 ptrs
    tail_owner_blk: torch.Tensor,  # (TAIL_SLOTS,) int32
    tail_valid_sub: torch.Tensor,  # (TAIL_SLOTS,) int32
    preset: ManifoldPreset,
    head_dim: int | None = None,
) -> None:
    """Graph-safe partial-block DC flush on request completion, preemption, or slot
    eviction.

    Each row of `evict_meta` encodes `(slot, phys_blk, sub_in_blk, sub_idx,
    valid_len)`.
    Rows with `valid_len <= 0` exit immediately on the first instruction (~2 us
    overhead).
    """
    M = evict_meta.shape[0]
    block_size, Hk = kv_cache.shape[1], kv_cache.shape[2]
    has_paged_tail = tail_k.ndim == 1 and tail_k.dtype == torch.uint64
    D = int(head_dim) if head_dim is not None else tail_k.shape[3]
    tail_slots = tail_owner_blk.shape[0] if has_paged_tail else tail_k.shape[0]
    if (
        M <= 0
        or block_size < TAIL_SUB_BLK
        or dc_subblock_size(block_size) != TAIL_SUB_BLK
        or not HAVE_TRITON
        or not (kv_cache.is_cuda or getattr(kv_cache, "is_xpu", False))
        or (D & (D - 1)) != 0
        or preset.k_bits != preset.v_bits
        or tail_slots <= 0
    ):
        return
    kv_sub4d = as_planar_subblocks(kv_cache, TAIL_SUB_BLK)
    layout = subblock_layout(D, preset, sub_blk=TAIL_SUB_BLK)
    if preset.k_bits == 2:
        cb, thr = get_lloyd_max_codebook(2, kv_cache.device)
        f_kern = _manifold_tail_flush_2b_kernel
    elif preset.k_bits == 4:
        cb, thr = get_lloyd_max_codebook(4, kv_cache.device)
        f_kern = _manifold_tail_flush_4b_kernel
    else:
        cb, thr = get_lloyd_max_5b_pos(kv_cache.device)
        f_kern = _manifold_tail_flush_5b_kernel
    em = evict_meta.to(torch.int32).contiguous()
    t_stride_s = (64 * Hk * D) if has_paged_tail else tail_k.stride(0)
    t_stride_t = (Hk * D) if has_paged_tail else tail_k.stride(1)
    t_stride_h = D if has_paged_tail else tail_k.stride(2)
    f_kern[(M, Hk)](
        em,
        em,
        em,
        tail_k,
        tail_v,
        tail_owner_blk,
        tail_valid_sub,
        kv_sub4d,
        cb,
        thr,
        5,
        t_stride_s,
        t_stride_t,
        t_stride_h,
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
        TAIL_SLOTS=tail_slots,
        HEAD_DIM=D,
        USE_PROJ_EXACT=preset.use_proj_exact,
        V_USE_PROJ_EXACT=preset.v_use_proj_exact,
        INV_ONE_MINUS_DELTA_K=(1.0 / (1.0 - LM_DELTA[preset.k_bits]))
        if preset.k_unbiased
        else 1.0,
        INV_ONE_MINUS_DELTA_V=(1.0 / (1.0 - LM_DELTA[preset.v_bits]))
        if preset.v_unbiased
        else 1.0,
        HAS_SLOT_IDS=True,
        IS_PARTIAL=True,
        HAS_PAGED_TAIL=has_paged_tail,
    )

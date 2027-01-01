# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton + inline PTX gather/dequant of paged nvfp4_ds_mla KV cache to e4m3."""

import torch

from vllm.triton_utils import tl, triton

_NVFP4_ROW_BYTES = 352
_MLA_HEAD_DIM = 576


@triton.jit
def _load128_unpack32_e2m1_to_e4m3_and_store256(
    dst_byte_ptr, src_nope_ptr, sf0_u32, sf1_u32, mask_i32
):
    # SM100 (Blackwell): e2m1 * e4m3 is exact in f16, so one rounding to e4m3
    # matches prims_ts in-kernel dequant (descale 1.0) bit-for-bit.
    # Each lane loads 16B packed FP4 (32 elems) via ld.global.cg.v4.u32
    # and writes 32B e4m3 via 256-bit st.global.L1::no_allocate.v8.u32.
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .pred p;
            .reg .b8 b0, b1, b2, b3, b4, b5, b6, b7;
            .reg .b16 sf16, dummy, e0, e1, e2, e3, e4, e5, e6, e7;
            .reg .b32 raw0_lo, raw0_hi, raw1_lo, raw1_hi, sf2, v0, v1, v2, v3;
            .reg .b32 o0, o1, o2, o3, o4, o5, o6, o7;

            setp.ne.s32 p, $5, 0;
            mov.u32 raw0_lo, 0;
            mov.u32 raw0_hi, 0;
            mov.u32 raw1_lo, 0;
            mov.u32 raw1_hi, 0;
        @p ld.global.cg.v4.u32 {raw0_lo, raw0_hi, raw1_lo, raw1_hi}, [$2];

            prmt.b32 sf2, $3, 0, 0x0000;
            mov.b32 {sf16, dummy}, sf2;
            cvt.rn.f16x2.e4m3x2 sf2, sf16;

            mov.b32 {b0, b1, b2, b3}, raw0_lo;
            cvt.rn.f16x2.e2m1x2 v0, b0;
            cvt.rn.f16x2.e2m1x2 v1, b1;
            cvt.rn.f16x2.e2m1x2 v2, b2;
            cvt.rn.f16x2.e2m1x2 v3, b3;
            mul.rn.f16x2 v0, v0, sf2;
            mul.rn.f16x2 v1, v1, sf2;
            mul.rn.f16x2 v2, v2, sf2;
            mul.rn.f16x2 v3, v3, sf2;
            cvt.rn.satfinite.e4m3x2.f16x2 e0, v0;
            cvt.rn.satfinite.e4m3x2.f16x2 e1, v1;
            cvt.rn.satfinite.e4m3x2.f16x2 e2, v2;
            cvt.rn.satfinite.e4m3x2.f16x2 e3, v3;
            mov.b32 o0, {e0, e1};
            mov.b32 o1, {e2, e3};

            mov.b32 {b4, b5, b6, b7}, raw0_hi;
            cvt.rn.f16x2.e2m1x2 v0, b4;
            cvt.rn.f16x2.e2m1x2 v1, b5;
            cvt.rn.f16x2.e2m1x2 v2, b6;
            cvt.rn.f16x2.e2m1x2 v3, b7;
            mul.rn.f16x2 v0, v0, sf2;
            mul.rn.f16x2 v1, v1, sf2;
            mul.rn.f16x2 v2, v2, sf2;
            mul.rn.f16x2 v3, v3, sf2;
            cvt.rn.satfinite.e4m3x2.f16x2 e4, v0;
            cvt.rn.satfinite.e4m3x2.f16x2 e5, v1;
            cvt.rn.satfinite.e4m3x2.f16x2 e6, v2;
            cvt.rn.satfinite.e4m3x2.f16x2 e7, v3;
            mov.b32 o2, {e4, e5};
            mov.b32 o3, {e6, e7};

            prmt.b32 sf2, $4, 0, 0x0000;
            mov.b32 {sf16, dummy}, sf2;
            cvt.rn.f16x2.e4m3x2 sf2, sf16;

            mov.b32 {b0, b1, b2, b3}, raw1_lo;
            cvt.rn.f16x2.e2m1x2 v0, b0;
            cvt.rn.f16x2.e2m1x2 v1, b1;
            cvt.rn.f16x2.e2m1x2 v2, b2;
            cvt.rn.f16x2.e2m1x2 v3, b3;
            mul.rn.f16x2 v0, v0, sf2;
            mul.rn.f16x2 v1, v1, sf2;
            mul.rn.f16x2 v2, v2, sf2;
            mul.rn.f16x2 v3, v3, sf2;
            cvt.rn.satfinite.e4m3x2.f16x2 e0, v0;
            cvt.rn.satfinite.e4m3x2.f16x2 e1, v1;
            cvt.rn.satfinite.e4m3x2.f16x2 e2, v2;
            cvt.rn.satfinite.e4m3x2.f16x2 e3, v3;
            mov.b32 o4, {e0, e1};
            mov.b32 o5, {e2, e3};

            mov.b32 {b4, b5, b6, b7}, raw1_hi;
            cvt.rn.f16x2.e2m1x2 v0, b4;
            cvt.rn.f16x2.e2m1x2 v1, b5;
            cvt.rn.f16x2.e2m1x2 v2, b6;
            cvt.rn.f16x2.e2m1x2 v3, b7;
            mul.rn.f16x2 v0, v0, sf2;
            mul.rn.f16x2 v1, v1, sf2;
            mul.rn.f16x2 v2, v2, sf2;
            mul.rn.f16x2 v3, v3, sf2;
            cvt.rn.satfinite.e4m3x2.f16x2 e4, v0;
            cvt.rn.satfinite.e4m3x2.f16x2 e5, v1;
            cvt.rn.satfinite.e4m3x2.f16x2 e6, v2;
            cvt.rn.satfinite.e4m3x2.f16x2 e7, v3;
            mov.b32 o6, {e4, e5};
            mov.b32 o7, {e6, e7};

            @p st.global.L1::no_allocate.v8.u32 [$1], {o0, o1, o2, o3, o4, o5, o6, o7};
            mov.u32 $0, 0;
        }
        """,
        constraints="=r,l,l,r,r,r",
        args=[dst_byte_ptr, src_nope_ptr, sf0_u32, sf1_u32, mask_i32],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "total_tokens",
        "block_table_stride",
        "cache_block_stride",
    ],
    do_not_specialize_on_alignment=[
        "block_table_ptr",
        "workspace_starts_ptr",
        "gather_req_ids_ptr",
        "tok_starts_ptr",
    ],
)
def _gather_nvfp4_to_e4m3_kernel(
    src_ptr,
    dst_ptr,
    block_table_ptr,
    workspace_starts_ptr,
    gather_req_ids_ptr,
    tok_starts_ptr,
    num_reqs,
    total_tokens,
    block_table_stride,
    cache_block_stride,
    cache_entry_stride,
    dst_entry_stride,
    BLOCK_SIZE: tl.constexpr,
    TOKENS_PER_CTA: tl.constexpr,
    HAS_GATHER_REQ_IDS: tl.constexpr,
    HAS_TOK_STARTS: tl.constexpr,
):
    pid = tl.program_id(0)
    t_offs = pid * TOKENS_PER_CTA + tl.arange(0, TOKENS_PER_CTA)
    t_mask = t_offs < total_tokens

    lo = tl.zeros([TOKENS_PER_CTA], dtype=tl.int32)
    hi = tl.full([TOKENS_PER_CTA], num_reqs - 1, dtype=tl.int32)
    while tl.max((lo < hi).to(tl.int32), axis=0) != 0:
        mid = (lo + hi + 1) >> 1
        ws = tl.load(workspace_starts_ptr + mid, mask=t_mask, other=0)
        cond = ws <= t_offs
        lo = tl.where(cond, mid, lo)
        hi = tl.where(cond, hi, mid - 1)
    req_id = lo
    ws_start = tl.load(workspace_starts_ptr + req_id, mask=t_mask, other=0)
    tok_off = t_offs - ws_start
    if HAS_TOK_STARTS:
        tok_off = tok_off + tl.load(tok_starts_ptr + req_id, mask=t_mask, other=0)
    bt_row = (
        tl.load(gather_req_ids_ptr + req_id, mask=t_mask, other=0)
        if HAS_GATHER_REQ_IDS
        else req_id
    )
    blk_idx = tok_off // BLOCK_SIZE
    in_blk = tok_off % BLOCK_SIZE
    phys_blk = tl.load(
        block_table_ptr + bt_row * block_table_stride + blk_idx,
        mask=t_mask,
        other=0,
    )
    tok_src_base = (
        phys_blk.to(tl.int64) * cache_block_stride
        + in_blk.to(tl.int64) * cache_entry_stride
    )
    tok_dst_base = t_offs.to(tl.int64) * dst_entry_stride

    s = tl.arange(0, 16)
    s0 = s * 2
    s1 = s * 2 + 1
    # Matches nvfp4_sf_byte() in csrc/nvfp4_ds_mla_cache_kernels.cu.
    sf_perm0 = 8 * (s0 & 3) + (s0 >> 2)
    sf_perm1 = 8 * (s1 & 3) + (s1 >> 2)

    sf0_u32 = tl.load(
        src_ptr + tok_src_base[:, None] + 320 + sf_perm0[None, :],
        mask=t_mask[:, None],
        other=0,
    ).to(tl.uint32)
    sf1_u32 = tl.load(
        src_ptr + tok_src_base[:, None] + 320 + sf_perm1[None, :],
        mask=t_mask[:, None],
        other=0,
    ).to(tl.uint32)

    src_nope_ptr = src_ptr.to(tl.uint64) + tok_src_base[:, None] + (s[None, :] * 16)
    dst_elem_ptr = dst_ptr.to(tl.uint64) + tok_dst_base[:, None] + (s[None, :] * 32)
    mask_2d = tl.broadcast_to(t_mask[:, None].to(tl.int32), [TOKENS_PER_CTA, 16])
    _load128_unpack32_e2m1_to_e4m3_and_store256(
        dst_elem_ptr, src_nope_ptr, sf0_u32, sf1_u32, mask_2d
    )

    # RoPE is already unscaled e4m3 at bytes [256, 320); copy 16 x uint32.
    src_u32_ptr = src_ptr.to(tl.pointer_type(tl.uint32))
    dst_u32_ptr = dst_ptr.to(tl.pointer_type(tl.uint32))
    rope = tl.load(
        src_u32_ptr + (tok_src_base[:, None] >> 2) + 64 + s[None, :],
        mask=t_mask[:, None],
        other=0,
    )
    tl.store(
        dst_u32_ptr + (tok_dst_base[:, None] >> 2) + 128 + s[None, :],
        rope,
        mask=t_mask[:, None],
        cache_modifier=".cs",
    )


def triton_gather_nvfp4_to_e4m3(
    src_cache: torch.Tensor,
    dst_fp8: torch.Tensor,
    block_table: torch.Tensor,
    workspace_starts: torch.Tensor,
    num_reqs: int,
    *,
    gather_req_ids: torch.Tensor | None = None,
    tok_starts: torch.Tensor | None = None,
) -> None:
    """Gather paged `nvfp4_ds_mla` KV cache into contiguous `[total_tokens, 576]`
    `float8_e4m3fn` (descale 1.0)."""
    total_tokens = dst_fp8.shape[0]
    if total_tokens == 0 or num_reqs == 0:
        return
    assert src_cache.ndim == 3 and dst_fp8.ndim == 2
    assert src_cache.dtype == torch.uint8 and src_cache.shape[2] == _NVFP4_ROW_BYTES
    assert src_cache.stride(2) == 1
    assert src_cache.stride(0) % 16 == 0 and src_cache.stride(1) % 16 == 0
    assert src_cache.data_ptr() % 16 == 0
    assert dst_fp8.dtype == torch.float8_e4m3fn and dst_fp8.shape[1] == _MLA_HEAD_DIM
    dst_u8 = dst_fp8.view(torch.uint8)
    assert dst_u8.stride(1) == 1 and dst_u8.stride(0) % 32 == 0
    assert dst_u8.data_ptr() % 32 == 0
    assert block_table.ndim == 2 and block_table.dtype == torch.int32
    assert block_table.stride(1) == 1
    assert workspace_starts.ndim == 1 and workspace_starts.dtype == torch.int32
    assert workspace_starts.is_contiguous() and workspace_starts.shape[0] >= num_reqs
    has_req_ids = gather_req_ids is not None
    if gather_req_ids is not None:
        assert gather_req_ids.ndim == 1 and gather_req_ids.dtype == torch.int32
        assert gather_req_ids.is_contiguous() and gather_req_ids.shape[0] >= num_reqs
    has_tok_starts = tok_starts is not None
    if tok_starts is not None:
        assert tok_starts.ndim == 1 and tok_starts.dtype == torch.int32
        assert tok_starts.is_contiguous() and tok_starts.shape[0] >= num_reqs
    tokens_per_cta = 16
    grid = (triton.cdiv(total_tokens, tokens_per_cta),)
    _gather_nvfp4_to_e4m3_kernel[grid](
        src_cache,
        dst_u8,
        block_table,
        workspace_starts,
        gather_req_ids if gather_req_ids is not None else workspace_starts,
        tok_starts if tok_starts is not None else workspace_starts,
        num_reqs,
        total_tokens,
        block_table.stride(0),
        src_cache.stride(0),
        src_cache.stride(1),
        dst_u8.stride(0),
        BLOCK_SIZE=src_cache.shape[1],
        TOKENS_PER_CTA=tokens_per_cta,
        HAS_GATHER_REQ_IDS=has_req_ids,
        HAS_TOK_STARTS=has_tok_starts,
        num_warps=4,
    )


@triton.jit(
    do_not_specialize=[
        "req_offset",
        "num_chunk_rows",
        "in_stride",
        "out_stride",
    ],
    do_not_specialize_on_alignment=[
        "logical_topk_ptr",
        "req_ids_ptr",
        "ws_starts_ptr",
        "seq_lens_ptr",
        "tok_starts_ptr",
    ],
)
def _remap_nvfp4_flat_topk_kernel(
    logical_topk_ptr,
    req_ids_ptr,
    ws_starts_ptr,
    seq_lens_ptr,
    tok_starts_ptr,
    flat_topk_ptr,
    has_valid_ptr,
    req_offset,
    num_chunk_rows,
    in_stride,
    out_stride,
    TOPK_WIDTH: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_TOK_STARTS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    raw_req = tl.load(req_ids_ptr + row) - req_offset
    req_valid = (raw_req >= 0) & (raw_req < num_chunk_rows)
    safe_req = tl.where(req_valid, raw_req, 0)
    ws_start = tl.load(ws_starts_ptr + safe_req)
    seq_len = tl.load(seq_lens_ptr + safe_req)
    tok_start = tl.load(tok_starts_ptr + safe_req) if HAS_TOK_STARTS else 0

    any_valid = tl.zeros((), dtype=tl.int32)
    in_row = logical_topk_ptr + row * in_stride
    out_row = flat_topk_ptr + row * out_stride
    for k_off in tl.static_range(0, TOPK_WIDTH, BLOCK_K):
        k = k_off + tl.arange(0, BLOCK_K)
        k_mask = k < TOPK_WIDTH
        idx = tl.load(in_row + k, mask=k_mask, other=-1)
        ok = req_valid & k_mask & (idx >= tok_start) & (idx < seq_len)
        flat = tl.where(ok, idx - tok_start + ws_start, -1)
        tl.store(out_row + k, flat, mask=k_mask)
        any_valid = any_valid | tl.max(ok.to(tl.int32), axis=0)
    tl.store(has_valid_ptr + row, any_valid)


def triton_remap_nvfp4_flat_topk(
    logical_topk: torch.Tensor,
    req_ids: torch.Tensor,
    ws_starts: torch.Tensor,
    seq_lens: torch.Tensor,
    req_offset: int,
    *,
    tok_starts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Remap logical top-k indices to contiguous gathered KV workspace indices
    and compute per-row validity flags in a single fused kernel."""
    num_tokens, topk_width = logical_topk.shape
    num_chunk_rows = ws_starts.shape[0]
    flat_topk = torch.empty(
        (num_tokens, topk_width), dtype=torch.int32, device=logical_topk.device
    )
    has_valid = torch.empty(
        (num_tokens,), dtype=torch.int32, device=logical_topk.device
    )
    if num_tokens == 0:
        return flat_topk, has_valid
    assert logical_topk.dtype == torch.int32 and logical_topk.stride(1) == 1
    assert req_ids.dtype == torch.int32 and req_ids.is_contiguous()
    assert ws_starts.dtype == torch.int32 and ws_starts.is_contiguous()
    assert seq_lens.dtype == torch.int32 and seq_lens.is_contiguous()
    has_tok_starts = tok_starts is not None
    if tok_starts is not None:
        assert tok_starts.dtype == torch.int32 and tok_starts.is_contiguous()
    block_k = min(512, triton.next_power_of_2(topk_width))
    _remap_nvfp4_flat_topk_kernel[(num_tokens,)](
        logical_topk,
        req_ids,
        ws_starts,
        seq_lens,
        tok_starts if tok_starts is not None else ws_starts,
        flat_topk,
        has_valid,
        req_offset,
        num_chunk_rows,
        logical_topk.stride(0),
        flat_topk.stride(0),
        TOPK_WIDTH=topk_width,
        BLOCK_K=block_k,
        HAS_TOK_STARTS=has_tok_starts,
        num_warps=4,
    )
    return flat_topk, has_valid


@triton.jit
def _zero_empty_rows_kernel(
    out_ptr,
    has_valid_ptr,
    out_row_stride,
    row_elems,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if tl.load(has_valid_ptr + row) != 0:
        return
    base = out_ptr + row * out_row_stride
    for off in range(0, row_elems, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        tl.store(base + idx, 0.0, mask=idx < row_elems)


def triton_zero_empty_rows(out: torch.Tensor, has_valid: torch.Tensor) -> None:
    """Zero rows of `out` `[T, H, D]` where `has_valid[t] == 0`, exiting
    immediately on valid rows."""
    num_tokens = out.shape[0]
    if num_tokens == 0:
        return
    flat = out.reshape(num_tokens, -1)
    assert flat.stride(1) == 1
    _zero_empty_rows_kernel[(num_tokens,)](
        flat,
        has_valid,
        flat.stride(0),
        flat.shape[1],
        BLOCK=1024,
        num_warps=4,
    )

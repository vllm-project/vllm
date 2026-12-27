# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools
import math
from collections.abc import Callable

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.mxfp4_mla.read import load_mxfp4_rows

if current_platform.is_rocm():
    from vllm.platforms.rocm import _ON_GFX942, _ON_GFX950, get_cdna_version
else:
    _ON_GFX942 = False
    _ON_GFX950 = False

    def get_cdna_version() -> int:
        return 0


logger = init_logger(__name__)


@functools.lru_cache
def _decode_cu_count() -> int:
    try:
        return torch.cuda.get_device_properties(0).multi_processor_count
    except Exception:
        return 256  # For gfx950 arch, gated behind a fallback path for other archs.


@functools.cache
def _get_aiter_sparse_prefill_opus() -> Callable[..., torch.Tensor] | None:
    from vllm._aiter_ops import rocm_aiter_ops

    if not rocm_aiter_ops.is_mla_enabled():
        return None
    try:
        from aiter.ops.pa_sparse_prefill_opus import pa_sparse_prefill_opus
    except ImportError:
        return None
    logger.info_once("Using AITER OPUS for large sparse MLA prefill on gfx950")
    return pa_sparse_prefill_opus


# Conservative perf gate, not a correctness bound: OPUS is correct for any query
# count, but Triton stays faster below this measured crossover.
_GFX950_AITER_SPARSE_PREFILL_OPUS_MIN_QUERIES = 1024
# gfx942 gate against the in-tree ragged prefill, not the gfx950 OPUS
# crossover. MI325, H=16, D=512, bf16: from 512 rows AITER is ahead at
# top-k 128, 512, and 2048. At 256 rows and top-k 128 the ratio is 1.04,
# on a flat ~0.025 ms.
_GFX942_AITER_PA_PREFILL_SPARSE_MIN_QUERIES = 512


def _can_use_aiter_pa_prefill_sparse(q: torch.Tensor, kv: torch.Tensor) -> bool:
    """Cheap gate. The AITER import runs only after this passes."""
    from vllm._aiter_ops import rocm_aiter_ops

    return (
        get_cdna_version() == 3
        and rocm_aiter_ops.is_mla_enabled()
        and q.shape[0] >= _GFX942_AITER_PA_PREFILL_SPARSE_MIN_QUERIES
        and q.dtype in (torch.bfloat16, torch.float16)
        and kv.dtype == q.dtype
    )


_DSV4_SPARSE_NOPE_DIM = 448
_DSV4_SPARSE_ROPE_DIM = 64


def _validate_sparse_dims(
    head_dim: int,
    nope_head_dim: int,
    rope_head_dim: int,
    op_name: str,
) -> None:
    assert head_dim > 0, f"{op_name} expected a positive head_dim, got {head_dim}"
    assert nope_head_dim > 0, (
        f"{op_name} expected a positive NoPE dimension, got {nope_head_dim}"
    )
    assert rope_head_dim >= 0, (
        f"{op_name} expected a non-negative RoPE dimension, got {rope_head_dim}"
    )
    assert head_dim == nope_head_dim + rope_head_dim, (
        f"{op_name} expected head_dim={nope_head_dim + rope_head_dim}, got {head_dim}"
    )


def _validate_dsv4_sparse_dims(
    head_dim: int,
    nope_head_dim: int,
    rope_head_dim: int,
    op_name: str,
) -> None:
    _validate_sparse_dims(head_dim, nope_head_dim, rope_head_dim, op_name)
    assert (
        nope_head_dim == _DSV4_SPARSE_NOPE_DIM
        and rope_head_dim == _DSV4_SPARSE_ROPE_DIM
    ), (
        f"{op_name} expects {_DSV4_SPARSE_NOPE_DIM} NoPE dims and "
        f"{_DSV4_SPARSE_ROPE_DIM} RoPE dims"
    )


@triton.jit
def _count_valid_row_entries_kernel(
    indices_ptr,
    lengths_ptr,
    counts_ptr,
    indptr_ptr,
    indices_stride0,
    num_rows_limit,
    num_queries,
    row_width,
    BLOCK_R: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # The scan fills indptr[1:], so write indptr[0] here and skip a zero fill.
    if pid == 0:
        tl.store(indptr_ptr, 0)

    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    row_ok = rows < num_queries
    row_len = tl.load(lengths_ptr + rows, mask=row_ok, other=0)

    acc = tl.zeros((BLOCK_R,), dtype=tl.int32)
    for start in range(0, row_width, BLOCK_W):
        cols = start + tl.arange(0, BLOCK_W)
        in_row = cols[None, :] < row_width
        vals = tl.load(
            indices_ptr + rows[:, None] * indices_stride0 + cols[None, :],
            mask=row_ok[:, None] & in_row,
            other=-1,
        ).to(tl.int32)
        keep = (
            row_ok[:, None] & in_row & (cols[None, :] < row_len[:, None]) & (vals >= 0)
        )
        if num_rows_limit >= 0:
            keep = keep & (vals < num_rows_limit)
        acc += tl.sum(keep.to(tl.int32), axis=1)

    tl.store(counts_ptr + rows, acc, mask=row_ok)


@triton.jit
def _compact_dense_row_to_ragged_kernel(
    indices_ptr,
    lengths_ptr,
    indptr_ptr,
    out_ptr,
    indices_stride0,
    num_rows_limit,
    row_width,
    BLOCK_W: tl.constexpr,
):
    row_idx = tl.program_id(0)
    row_len = tl.load(lengths_ptr + row_idx)
    out_start = tl.load(indptr_ptr + row_idx)

    written = 0
    for start in range(0, row_width, BLOCK_W):
        cols = start + tl.arange(0, BLOCK_W)
        in_row = cols < row_width
        vals = tl.load(
            indices_ptr + row_idx * indices_stride0 + cols, mask=in_row, other=-1
        ).to(tl.int32)
        keep = in_row & (cols < row_len) & (vals >= 0)
        if num_rows_limit >= 0:
            keep = keep & (vals < num_rows_limit)
        rank = tl.cumsum(keep.to(tl.int32), axis=0) - 1
        tl.store(out_ptr + out_start + written + rank, vals, mask=keep)
        written += tl.sum(keep.to(tl.int32), axis=0)


def build_ragged_indices_from_dense(
    indices: torch.Tensor,
    lengths: torch.Tensor,
    num_rows: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    indices = indices.reshape(indices.shape[0], -1)
    lengths = lengths.to(device=indices.device, dtype=torch.int32).reshape(-1)
    assert lengths.numel() == indices.shape[0], (
        f"Expected one length per row, got {lengths.shape} for indices {indices.shape}"
    )

    max_width = indices.shape[1] if indices.ndim == 2 else 0
    # Both kernels bound the row by row_width and row_len, so no clamp needed.
    lengths = lengths.contiguous()

    # Dense rows reserve slots they may not fill, leaving -1 anywhere in the
    # first `lengths` entries. Keep only the valid ones, since the consumers
    # index the KV pool without checking the sign.
    num_queries = indices.shape[0]
    # max_width is whatever the caller packed (align(topk + window, 128) for the
    # V4.1 indexer) and nothing caps it, so loop the row rather than size the
    # block by it.
    block = min(triton.next_power_of_2(max_width), 1024) if max_width > 0 else 1
    counts = torch.empty(num_queries, dtype=torch.int32, device=indices.device)
    indptr = torch.empty(num_queries + 1, dtype=torch.int32, device=indices.device)
    if num_queries > 0 and max_width > 0:
        # A program per row only gets row_width elements, which is launch
        # bound for narrow rows. Tile rows to fill the block.
        block_r = max(1, 1024 // block)
        _count_valid_row_entries_kernel[(triton.cdiv(num_queries, block_r),)](
            indices,
            lengths,
            counts,
            indptr,
            indices.stride(0),
            int(num_rows),
            num_queries,
            max_width,
            BLOCK_R=block_r,
            BLOCK_W=block,
        )
    else:
        counts.zero_()
        indptr.zero_()

    torch.cumsum(counts, dim=0, out=indptr[1:])

    if indices.numel() == 0:
        flat = torch.empty(0, dtype=torch.int32, device=indices.device)
    else:
        flat = torch.empty(
            indices.shape[0] * max_width,
            dtype=torch.int32,
            device=indices.device,
        )
        if flat.numel() > 0:
            _compact_dense_row_to_ragged_kernel[(indices.shape[0],)](
                indices,
                lengths,
                indptr,
                flat,
                indices.stride(0),
                int(num_rows),
                max_width,
                BLOCK_W=block,
            )

    return flat, indptr


def _as_int32_contiguous_1d(x: torch.Tensor) -> torch.Tensor:
    if x.dtype == torch.int32 and x.ndim == 1 and x.is_contiguous():
        return x
    return x.to(torch.int32).contiguous()


@triton.jit
def _sparse_kv_row_offset(slot, stride):
    # A global token slot fits in int32, but its byte/element offset may not.
    return slot.to(tl.int64) * stride


@triton.jit
def _sparse_attn_prefill_ragged_kernel(
    q_ptr,
    kv_ptr,
    kv_indices_ptr,
    kv_indptr_ptr,
    attn_sink_ptr,
    out_ptr,
    q_stride_t,
    q_stride_h,
    q_stride_d,
    kv_stride_n,
    kv_stride_d,
    out_stride_t,
    out_stride_h,
    out_stride_d,
    num_heads,
    head_dim,
    num_kv,
    scale,
    HAS_ATTN_SINK: tl.constexpr,
    IS_MXFP4: tl.constexpr,
    OUT_DV: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    query_idx = tl.program_id(0)
    pid_h = tl.program_id(1)

    head_offsets = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    dim_offsets = tl.arange(0, BLOCK_D)
    head_mask = head_offsets < num_heads
    dim_mask = dim_offsets < head_dim

    q = tl.load(
        q_ptr
        + query_idx * q_stride_t
        + head_offsets[:, None] * q_stride_h
        + dim_offsets[None, :] * q_stride_d,
        mask=head_mask[:, None] & dim_mask[None, :],
        other=0.0,
    )

    neg_large = -3.4028234663852886e38
    m_i = tl.full((BLOCK_H,), neg_large, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)

    kv_start = tl.load(kv_indptr_ptr + query_idx)
    kv_end = tl.load(kv_indptr_ptr + query_idx + 1)
    kv_len = kv_end - kv_start

    k_offsets = tl.arange(0, BLOCK_K)
    slot = tl.load(
        kv_indices_ptr + kv_start + k_offsets, mask=k_offsets < kv_len, other=-1
    )
    for k_start in tl.range(0, kv_len, BLOCK_K):
        k_pos = k_start + k_offsets
        in_range = k_pos < kv_len
        valid = in_range & (slot >= 0) & (slot < num_kv)
        safe_slot = tl.where(valid, slot, 0)

        if IS_MXFP4:
            # mxfp4_mla: kv_stride_n is the packed row pitch in bytes.
            kv = load_mxfp4_rows(
                kv_ptr, safe_slot, valid, kv_stride_n, BLOCK_K, BLOCK_D
            ).to(q.dtype)
        else:
            kv = tl.load(
                kv_ptr
                + _sparse_kv_row_offset(safe_slot[:, None], kv_stride_n)
                + dim_offsets[None, :] * kv_stride_d,
                mask=valid[:, None] & dim_mask[None, :],
                other=0.0,
            )

        next_k_pos = k_start + BLOCK_K + k_offsets
        slot = tl.load(
            kv_indices_ptr + kv_start + next_k_pos, mask=next_k_pos < kv_len, other=-1
        )

        scores = tl.dot(q, tl.trans(kv)) * scale
        scores = tl.where(head_mask[:, None] & valid[None, :], scores, neg_large)

        m_block = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        p = tl.where(head_mask[:, None] & valid[None, :], p, 0.0)
        l_new = l_i * alpha + tl.sum(p, axis=1)

        acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv)
        m_i = m_new
        l_i = l_new

    if HAS_ATTN_SINK:
        sink = tl.load(
            attn_sink_ptr + head_offsets, mask=head_mask, other=neg_large
        ).to(tl.float32)
        m_final = tl.maximum(m_i, sink)
        alpha = tl.exp(m_i - m_final)
        l_final = l_i * alpha + tl.exp(sink - m_final)
        denom = tl.maximum(l_final, 1.0e-30)
        out = tl.where(
            l_final[:, None] > 0.0,
            (acc * alpha[:, None]) / denom[:, None],
            0.0,
        )
    else:
        denom = tl.maximum(l_i, 1.0e-30)
        out = tl.where(l_i[:, None] > 0.0, acc / denom[:, None], 0.0)

    tl.store(
        out_ptr
        + query_idx * out_stride_t
        + head_offsets[:, None] * out_stride_h
        + dim_offsets[None, :] * out_stride_d,
        out,
        mask=head_mask[:, None] & (dim_offsets[None, :] < OUT_DV),
    )


@triton.jit
def _sparse_attn_decode_ragged_bf16_partial_kernel(
    q_ptr,
    kv_ptr,
    kv_indices_ptr,
    kv_indptr_ptr,
    part_m_ptr,
    part_l_ptr,
    part_acc_ptr,
    q_stride_t,
    q_stride_h,
    q_stride_d,
    kv_stride_n,
    kv_stride_d,
    pm_stride0,
    pm_stride_s,
    pa_stride0,
    pa_stride_s,
    pa_stride_h,
    num_heads,
    head_dim,
    num_kv,
    scale,
    IS_MXFP4: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    query_idx = tl.program_id(0)
    split_id = tl.program_id(1)
    pid_h = tl.program_id(2)

    head_offsets = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    dim_offsets = tl.arange(0, BLOCK_D)
    head_mask = head_offsets < num_heads
    dim_mask = dim_offsets < head_dim

    q = tl.load(
        q_ptr
        + query_idx * q_stride_t
        + head_offsets[:, None] * q_stride_h
        + dim_offsets[None, :] * q_stride_d,
        mask=head_mask[:, None] & dim_mask[None, :],
        other=0.0,
    )

    neg_large = -3.4028234663852886e38
    m_i = tl.full((BLOCK_H,), neg_large, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)

    kv_start = tl.load(kv_indptr_ptr + query_idx)
    kv_end = tl.load(kv_indptr_ptr + query_idx + 1)
    kv_len = kv_end - kv_start
    chunk = (kv_len + NUM_SPLITS - 1) // NUM_SPLITS
    kv_lo = split_id * chunk
    kv_hi = tl.minimum(kv_lo + chunk, kv_len)

    k_offsets = tl.arange(0, BLOCK_K)
    slot = tl.load(
        kv_indices_ptr + kv_start + kv_lo + k_offsets,
        mask=kv_lo + k_offsets < kv_hi,
        other=-1,
    )
    for k_start in tl.range(kv_lo, kv_hi, BLOCK_K):
        k_pos = k_start + k_offsets
        in_range = k_pos < kv_hi
        valid = in_range & (slot >= 0) & (slot < num_kv)
        safe_slot = tl.where(valid, slot, 0)

        if IS_MXFP4:
            # mxfp4_mla: kv_stride_n is the packed row pitch in bytes.
            kv = load_mxfp4_rows(
                kv_ptr, safe_slot, valid, kv_stride_n, BLOCK_K, BLOCK_D
            ).to(q.dtype)
        else:
            kv = tl.load(
                kv_ptr
                + _sparse_kv_row_offset(safe_slot[:, None], kv_stride_n)
                + dim_offsets[None, :] * kv_stride_d,
                mask=valid[:, None] & dim_mask[None, :],
                other=0.0,
            )

        next_k_pos = k_start + BLOCK_K + k_offsets
        slot = tl.load(
            kv_indices_ptr + kv_start + next_k_pos, mask=next_k_pos < kv_hi, other=-1
        )

        scores = tl.dot(q, tl.trans(kv)) * scale
        scores = tl.where(head_mask[:, None] & valid[None, :], scores, neg_large)

        m_block = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        p = tl.where(head_mask[:, None] & valid[None, :], p, 0.0)
        l_new = l_i * alpha + tl.sum(p, axis=1)

        acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv)
        m_i = m_new
        l_i = l_new

    # Every launched slot is written; empty splits store the (neg_large, 0.0)
    # sentinel the reduce combines to nothing.
    pm_base = query_idx * pm_stride0 + split_id * pm_stride_s + head_offsets
    tl.store(part_m_ptr + pm_base, m_i, mask=head_mask)
    tl.store(part_l_ptr + pm_base, l_i, mask=head_mask)
    tl.store(
        part_acc_ptr
        + query_idx * pa_stride0
        + split_id * pa_stride_s
        + head_offsets[:, None] * pa_stride_h
        + dim_offsets[None, :],
        acc,
        mask=head_mask[:, None] & dim_mask[None, :],
    )


@triton.jit
def _decode_e8m0_scales_triton(encoded_scales):
    scale_bits = encoded_scales.to(tl.int32) << 23
    scale_bits = tl.where(encoded_scales == 0, 1 << 22, scale_bits)
    return scale_bits.to(tl.float32, bitcast=True)


@triton.jit
def _load_fp8_ds_mla_nope_exact_chunk(
    token_data_ptr,
    token_scale_ptr,
    valid,
    CHUNK_START: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IS_FNUZ: tl.constexpr,
):
    offsets = CHUNK_START + tl.arange(0, CHUNK_SIZE)
    x_uint8 = tl.load(
        token_data_ptr[:, None] + offsets[None, :],
        mask=valid[:, None],
        other=0,
    )
    scale_offsets = CHUNK_START // 64 + tl.arange(0, CHUNK_SIZE // 64)
    encoded_scales = tl.load(
        token_scale_ptr[:, None] + scale_offsets[None, :],
        mask=valid[:, None],
        other=127,
    )
    scales = _decode_e8m0_scales_triton(encoded_scales)
    scales = tl.broadcast_to(scales[:, :, None], (BLOCK_K, CHUNK_SIZE // 64, 64))
    scales = tl.reshape(scales, (BLOCK_K, CHUNK_SIZE))
    if IS_FNUZ:
        x_f32 = x_uint8.to(tl.float8e4b8, bitcast=True).to(tl.bfloat16).to(tl.float32)
    else:
        x_f32 = x_uint8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    value = (x_f32 * scales).to(tl.bfloat16)
    zero = tl.zeros((BLOCK_K, CHUNK_SIZE), dtype=tl.bfloat16)
    return tl.where(valid[:, None], value, zero)


@triton.jit
def _load_fp8_ds_mla_tail128(
    token_data_ptr,
    token_scale_ptr,
    valid,
    NOPE_DIM: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IS_FNUZ: tl.constexpr,
):
    tail_offsets = 384 + tl.arange(0, 128)
    nope_mask = tail_offsets < NOPE_DIM
    x_uint8 = tl.load(
        token_data_ptr[:, None] + tail_offsets[None, :],
        mask=valid[:, None] & nope_mask[None, :],
        other=0,
    )
    scale_offsets = 6 + tl.arange(0, 2)
    scale_mask = scale_offsets < NOPE_DIM // 64
    encoded_scales = tl.load(
        token_scale_ptr[:, None] + scale_offsets[None, :],
        mask=valid[:, None] & scale_mask[None, :],
        other=127,
    )
    scales = _decode_e8m0_scales_triton(encoded_scales)
    scales = tl.broadcast_to(scales[:, :, None], (BLOCK_K, 2, 64))
    scales = tl.reshape(scales, (BLOCK_K, 128))
    if IS_FNUZ:
        x_f32 = x_uint8.to(tl.float8e4b8, bitcast=True).to(tl.bfloat16).to(tl.float32)
    else:
        x_f32 = x_uint8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    nope = (x_f32 * scales).to(tl.bfloat16)

    rope_ptr = (token_data_ptr + NOPE_DIM).to(tl.pointer_type(tl.bfloat16))
    rope = tl.load(
        rope_ptr[:, None] + (tail_offsets[None, :] - NOPE_DIM),
        mask=valid[:, None] & ~nope_mask[None, :],
        other=0.0,
    )
    value = tl.where(nope_mask[None, :], nope, rope)
    zero = tl.zeros((BLOCK_K, 128), dtype=tl.bfloat16)
    return tl.where(valid[:, None], value, zero)


@triton.jit
def _sparse_attn_decode_ragged_kernel(
    q_ptr,
    main_cache_ptr,
    main_indices_ptr,
    main_indptr_ptr,
    extra_cache_ptr,
    extra_indices_ptr,
    extra_indptr_ptr,
    attn_sink_ptr,
    out_ptr,
    q_stride0,
    q_stride1,
    out_stride0,
    out_stride1,
    main_cache_stride0,
    extra_cache_stride0,
    main_num_rows,
    extra_num_rows,
    main_block_size,
    extra_block_size,
    scale,
    num_heads,
    HAS_ATTN_SINK: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    NOPE_BLOCK: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    # SWA K-cache (main): C++ encoder writes FNUZ on gfx942, OCP on gfx950.
    # Compressed K-cache (extra): Triton encoder writes OCP everywhere.
    IS_FNUZ_MAIN: tl.constexpr,
    IS_FNUZ_EXTRA: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    query_idx = tl.program_id(0)
    pid_h = tl.program_id(1)

    head_offsets = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    head_mask = head_offsets < num_heads
    nope_offsets = tl.arange(0, NOPE_BLOCK)
    nope_mask = nope_offsets < NOPE_DIM
    rope_offsets = tl.arange(0, ROPE_DIM)

    q_row_ptr = q_ptr + query_idx * q_stride0 + head_offsets[:, None] * q_stride1
    q_nope = tl.load(
        q_row_ptr + nope_offsets[None, :],
        mask=head_mask[:, None] & nope_mask[None, :],
        other=0.0,
    )
    q_rope = tl.load(
        q_row_ptr + NOPE_DIM + rope_offsets[None, :],
        mask=head_mask[:, None],
        other=0.0,
    )

    neg_large = -3.4028234663852886e38
    m_i = tl.full((BLOCK_H,), neg_large, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc_nope = tl.zeros((BLOCK_H, NOPE_BLOCK), dtype=tl.float32)
    acc_rope = tl.zeros((BLOCK_H, ROPE_DIM), dtype=tl.float32)
    k_offsets = tl.arange(0, BLOCK_K)

    main_start = tl.load(main_indptr_ptr + query_idx)
    main_end = tl.load(main_indptr_ptr + query_idx + 1)
    main_len = main_end - main_start

    zero_nope = tl.zeros((BLOCK_K, NOPE_BLOCK), dtype=tl.bfloat16)
    zero_rope = tl.zeros((BLOCK_K, ROPE_DIM), dtype=tl.bfloat16)

    for k_start in tl.range(0, main_len, BLOCK_K):
        k_pos = k_start + k_offsets
        in_range = k_pos < main_len
        slot = tl.load(main_indices_ptr + main_start + k_pos, mask=in_range, other=-1)
        valid = in_range & (slot >= 0) & (slot < main_num_rows)
        safe_slot = tl.where(valid, slot, 0)

        block_idx = safe_slot // main_block_size
        pos_in_block = safe_slot % main_block_size
        cache_block_ptr = main_cache_ptr + block_idx.to(tl.int64) * main_cache_stride0
        token_data_ptr = cache_block_ptr + pos_in_block * 576
        token_scale_ptr = cache_block_ptr + main_block_size * 576 + pos_in_block * 8

        x_uint8 = tl.load(
            token_data_ptr[:, None] + nope_offsets[None, :],
            mask=valid[:, None] & nope_mask[None, :],
            other=0,
        )
        if IS_FNUZ_MAIN:
            x_fp8 = x_uint8.to(tl.float8e4b8, bitcast=True)
        else:
            x_fp8 = x_uint8.to(tl.float8e4nv, bitcast=True)
        encoded_scales = tl.load(
            token_scale_ptr[:, None] + nope_offsets[None, :] // 64,
            mask=valid[:, None] & nope_mask[None, :],
            other=127,
        )
        scales = tl.exp2(encoded_scales.to(tl.float32) - 127.0)
        k_nope = x_fp8.to(tl.bfloat16) * scales.to(tl.bfloat16)
        k_nope = tl.where(valid[:, None] & nope_mask[None, :], k_nope, zero_nope)
        k_nope = tl.where(k_nope == k_nope, k_nope, zero_nope)

        rope_ptr = (token_data_ptr + NOPE_DIM).to(tl.pointer_type(tl.bfloat16))
        k_rope = tl.load(
            rope_ptr[:, None] + rope_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        k_rope = tl.where(valid[:, None], k_rope, zero_rope)
        k_rope = tl.where(k_rope == k_rope, k_rope, zero_rope)

        scores = tl.dot(q_nope, tl.trans(k_nope)) + tl.dot(q_rope, tl.trans(k_rope))
        scores *= scale
        scores = tl.where(head_mask[:, None] & valid[None, :], scores, neg_large)

        m_block = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        p = tl.where(head_mask[:, None] & valid[None, :], p, 0.0)
        l_new = l_i * alpha + tl.sum(p, axis=1)

        acc_nope = acc_nope * alpha[:, None] + tl.dot(p.to(k_nope.dtype), k_nope)
        acc_rope = acc_rope * alpha[:, None] + tl.dot(p.to(k_rope.dtype), k_rope)
        m_i = m_new
        l_i = l_new

    if HAS_EXTRA:
        extra_start = tl.load(extra_indptr_ptr + query_idx)
        extra_end = tl.load(extra_indptr_ptr + query_idx + 1)
        extra_len = extra_end - extra_start

        for k_start in tl.range(0, extra_len, BLOCK_K):
            k_pos = k_start + k_offsets
            in_range = k_pos < extra_len
            slot = tl.load(
                extra_indices_ptr + extra_start + k_pos, mask=in_range, other=-1
            )
            valid = in_range & (slot >= 0) & (slot < extra_num_rows)
            safe_slot = tl.where(valid, slot, 0)

            block_idx = safe_slot // extra_block_size
            pos_in_block = safe_slot % extra_block_size
            cache_block_ptr = (
                extra_cache_ptr + block_idx.to(tl.int64) * extra_cache_stride0
            )
            token_data_ptr = cache_block_ptr + pos_in_block * 576
            token_scale_ptr = (
                cache_block_ptr + extra_block_size * 576 + pos_in_block * 8
            )

            x_uint8 = tl.load(
                token_data_ptr[:, None] + nope_offsets[None, :],
                mask=valid[:, None] & nope_mask[None, :],
                other=0,
            )
            if IS_FNUZ_EXTRA:
                x_fp8 = x_uint8.to(tl.float8e4b8, bitcast=True)
            else:
                x_fp8 = x_uint8.to(tl.float8e4nv, bitcast=True)
            encoded_scales = tl.load(
                token_scale_ptr[:, None] + nope_offsets[None, :] // 64,
                mask=valid[:, None] & nope_mask[None, :],
                other=127,
            )
            scales = tl.exp2(encoded_scales.to(tl.float32) - 127.0)
            k_nope = x_fp8.to(tl.bfloat16) * scales.to(tl.bfloat16)
            k_nope = tl.where(valid[:, None] & nope_mask[None, :], k_nope, zero_nope)
            k_nope = tl.where(k_nope == k_nope, k_nope, zero_nope)

            rope_ptr = (token_data_ptr + NOPE_DIM).to(tl.pointer_type(tl.bfloat16))
            k_rope = tl.load(
                rope_ptr[:, None] + rope_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            k_rope = tl.where(valid[:, None], k_rope, zero_rope)
            k_rope = tl.where(k_rope == k_rope, k_rope, zero_rope)

            scores = tl.dot(q_nope, tl.trans(k_nope)) + tl.dot(
                q_rope,
                tl.trans(k_rope),
            )
            scores *= scale
            scores = tl.where(head_mask[:, None] & valid[None, :], scores, neg_large)

            m_block = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_block)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new[:, None])
            p = tl.where(head_mask[:, None] & valid[None, :], p, 0.0)
            l_new = l_i * alpha + tl.sum(p, axis=1)

            acc_nope = acc_nope * alpha[:, None] + tl.dot(p.to(k_nope.dtype), k_nope)
            acc_rope = acc_rope * alpha[:, None] + tl.dot(p.to(k_rope.dtype), k_rope)
            m_i = m_new
            l_i = l_new

    if HAS_ATTN_SINK:
        sink = tl.load(
            attn_sink_ptr + head_offsets, mask=head_mask, other=neg_large
        ).to(tl.float32)
        m_final = tl.maximum(m_i, sink)
        alpha = tl.exp(m_i - m_final)
        l_final = l_i * alpha + tl.exp(sink - m_final)
        denom = tl.maximum(l_final, 1.0e-30)
        out_nope = tl.where(
            l_final[:, None] > 0.0,
            (acc_nope * alpha[:, None]) / denom[:, None],
            0.0,
        )
        out_rope = tl.where(
            l_final[:, None] > 0.0,
            (acc_rope * alpha[:, None]) / denom[:, None],
            0.0,
        )
    else:
        denom = tl.maximum(l_i, 1.0e-30)
        out_nope = tl.where(l_i[:, None] > 0.0, acc_nope / denom[:, None], 0.0)
        out_rope = tl.where(l_i[:, None] > 0.0, acc_rope / denom[:, None], 0.0)

    out_row_ptr = (
        out_ptr + query_idx * out_stride0 + head_offsets[:, None] * out_stride1
    )
    tl.store(
        out_row_ptr + nope_offsets[None, :],
        out_nope,
        mask=head_mask[:, None] & nope_mask[None, :],
    )
    tl.store(
        out_row_ptr + NOPE_DIM + rope_offsets[None, :],
        out_rope,
        mask=head_mask[:, None],
    )


@triton.jit
def _sparse_attn_decode_partial_kernel(
    q_ptr,
    main_cache_ptr,
    main_indices_ptr,
    main_indptr_ptr,
    extra_cache_ptr,
    extra_indices_ptr,
    extra_indptr_ptr,
    part_m_ptr,
    part_l_ptr,
    part_acc_ptr,
    q_stride0,
    q_stride1,
    main_cache_stride0,
    extra_cache_stride0,
    pm_stride0,
    pm_stride_s,
    pa_stride0,
    pa_stride_s,
    pa_stride_h,
    main_num_rows,
    extra_num_rows,
    main_block_size,
    extra_block_size,
    scale,
    num_heads,
    HAS_EXTRA: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    NOPE_BLOCK: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    # `main_cache` is the SWA K-cache (written by the C++ encoder, FNUZ on
    # gfx942 / OCP on gfx950). `extra_cache` is the compressed K-cache
    # (Triton encoder, OCP on every platform). Reading both with the same
    # `IS_FNUZ` would decode one of them with the wrong FNUZ/OCP scale ratio.
    IS_FNUZ_MAIN: tl.constexpr,
    IS_FNUZ_EXTRA: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    query_idx = tl.program_id(0)
    split_id = tl.program_id(1)
    pid_h = tl.program_id(2)

    head_offsets = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    head_mask = head_offsets < num_heads
    nope_offsets = tl.arange(0, NOPE_BLOCK)
    nope_mask = nope_offsets < NOPE_DIM
    rope_offsets = tl.arange(0, ROPE_DIM)

    q_row_ptr = q_ptr + query_idx * q_stride0 + head_offsets[:, None] * q_stride1
    q_nope = tl.load(
        q_row_ptr + nope_offsets[None, :],
        mask=head_mask[:, None] & nope_mask[None, :],
        other=0.0,
    )
    q_rope = tl.load(
        q_row_ptr + NOPE_DIM + rope_offsets[None, :],
        mask=head_mask[:, None],
        other=0.0,
    )

    neg_large = -3.4028234663852886e38
    m_i = tl.full((BLOCK_H,), neg_large, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc_nope = tl.zeros((BLOCK_H, NOPE_BLOCK), dtype=tl.float32)
    acc_rope = tl.zeros((BLOCK_H, ROPE_DIM), dtype=tl.float32)
    k_offsets = tl.arange(0, BLOCK_K)

    zero_nope = tl.zeros((BLOCK_K, NOPE_BLOCK), dtype=tl.bfloat16)
    zero_rope = tl.zeros((BLOCK_K, ROPE_DIM), dtype=tl.bfloat16)

    # Each split processes a contiguous slice of this query's main (SWA) and
    # extra (topk) segments. Slices are handled independently so a block never
    # straddles the main/extra boundary.
    main_start = tl.load(main_indptr_ptr + query_idx)
    main_end = tl.load(main_indptr_ptr + query_idx + 1)
    main_len = main_end - main_start
    main_chunk = (main_len + NUM_SPLITS - 1) // NUM_SPLITS
    main_lo = split_id * main_chunk
    main_hi = tl.minimum(main_lo + main_chunk, main_len)

    for k_start in tl.range(main_lo, main_hi, BLOCK_K, num_stages=NUM_STAGES):
        k_pos = k_start + k_offsets
        in_range = k_pos < main_hi
        slot = tl.load(main_indices_ptr + main_start + k_pos, mask=in_range, other=-1)
        valid = in_range & (slot >= 0) & (slot < main_num_rows)
        safe_slot = tl.where(valid, slot, 0)

        block_idx = safe_slot // main_block_size
        pos_in_block = safe_slot % main_block_size
        cache_block_ptr = main_cache_ptr + block_idx.to(tl.int64) * main_cache_stride0
        token_data_ptr = cache_block_ptr + pos_in_block * 576
        token_scale_ptr = cache_block_ptr + main_block_size * 576 + pos_in_block * 8

        x_uint8 = tl.load(
            token_data_ptr[:, None] + nope_offsets[None, :],
            mask=valid[:, None] & nope_mask[None, :],
            other=0,
        )
        if IS_FNUZ_MAIN:
            x_fp8 = x_uint8.to(tl.float8e4b8, bitcast=True)
        else:
            x_fp8 = x_uint8.to(tl.float8e4nv, bitcast=True)
        encoded_scales = tl.load(
            token_scale_ptr[:, None] + nope_offsets[None, :] // 64,
            mask=valid[:, None] & nope_mask[None, :],
            other=127,
        )
        scales = tl.exp2(encoded_scales.to(tl.float32) - 127.0)
        k_nope = x_fp8.to(tl.bfloat16) * scales.to(tl.bfloat16)
        k_nope = tl.where(valid[:, None] & nope_mask[None, :], k_nope, zero_nope)
        k_nope = tl.where(k_nope == k_nope, k_nope, zero_nope)

        rope_ptr = (token_data_ptr + NOPE_DIM).to(tl.pointer_type(tl.bfloat16))
        k_rope = tl.load(
            rope_ptr[:, None] + rope_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        k_rope = tl.where(valid[:, None], k_rope, zero_rope)
        k_rope = tl.where(k_rope == k_rope, k_rope, zero_rope)

        scores = tl.dot(q_nope, tl.trans(k_nope)) + tl.dot(q_rope, tl.trans(k_rope))
        scores *= scale
        scores = tl.where(head_mask[:, None] & valid[None, :], scores, neg_large)

        m_block = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        p = tl.where(head_mask[:, None] & valid[None, :], p, 0.0)
        l_new = l_i * alpha + tl.sum(p, axis=1)

        acc_nope = acc_nope * alpha[:, None] + tl.dot(p.to(k_nope.dtype), k_nope)
        acc_rope = acc_rope * alpha[:, None] + tl.dot(p.to(k_rope.dtype), k_rope)
        m_i = m_new
        l_i = l_new

    if HAS_EXTRA:
        extra_start = tl.load(extra_indptr_ptr + query_idx)
        extra_end = tl.load(extra_indptr_ptr + query_idx + 1)
        extra_len = extra_end - extra_start
        extra_chunk = (extra_len + NUM_SPLITS - 1) // NUM_SPLITS
        extra_lo = split_id * extra_chunk
        extra_hi = tl.minimum(extra_lo + extra_chunk, extra_len)

        for k_start in tl.range(extra_lo, extra_hi, BLOCK_K, num_stages=NUM_STAGES):
            k_pos = k_start + k_offsets
            in_range = k_pos < extra_hi
            slot = tl.load(
                extra_indices_ptr + extra_start + k_pos, mask=in_range, other=-1
            )
            valid = in_range & (slot >= 0) & (slot < extra_num_rows)
            safe_slot = tl.where(valid, slot, 0)

            block_idx = safe_slot // extra_block_size
            pos_in_block = safe_slot % extra_block_size
            cache_block_ptr = (
                extra_cache_ptr + block_idx.to(tl.int64) * extra_cache_stride0
            )
            token_data_ptr = cache_block_ptr + pos_in_block * 576
            token_scale_ptr = (
                cache_block_ptr + extra_block_size * 576 + pos_in_block * 8
            )

            x_uint8 = tl.load(
                token_data_ptr[:, None] + nope_offsets[None, :],
                mask=valid[:, None] & nope_mask[None, :],
                other=0,
            )
            if IS_FNUZ_EXTRA:
                x_fp8 = x_uint8.to(tl.float8e4b8, bitcast=True)
            else:
                x_fp8 = x_uint8.to(tl.float8e4nv, bitcast=True)
            encoded_scales = tl.load(
                token_scale_ptr[:, None] + nope_offsets[None, :] // 64,
                mask=valid[:, None] & nope_mask[None, :],
                other=127,
            )
            scales = tl.exp2(encoded_scales.to(tl.float32) - 127.0)
            k_nope = x_fp8.to(tl.bfloat16) * scales.to(tl.bfloat16)
            k_nope = tl.where(valid[:, None] & nope_mask[None, :], k_nope, zero_nope)
            k_nope = tl.where(k_nope == k_nope, k_nope, zero_nope)

            rope_ptr = (token_data_ptr + NOPE_DIM).to(tl.pointer_type(tl.bfloat16))
            k_rope = tl.load(
                rope_ptr[:, None] + rope_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            k_rope = tl.where(valid[:, None], k_rope, zero_rope)
            k_rope = tl.where(k_rope == k_rope, k_rope, zero_rope)

            scores = tl.dot(q_nope, tl.trans(k_nope)) + tl.dot(
                q_rope,
                tl.trans(k_rope),
            )
            scores *= scale
            scores = tl.where(head_mask[:, None] & valid[None, :], scores, neg_large)

            m_block = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_block)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new[:, None])
            p = tl.where(head_mask[:, None] & valid[None, :], p, 0.0)
            l_new = l_i * alpha + tl.sum(p, axis=1)

            acc_nope = acc_nope * alpha[:, None] + tl.dot(p.to(k_nope.dtype), k_nope)
            acc_rope = acc_rope * alpha[:, None] + tl.dot(p.to(k_rope.dtype), k_rope)
            m_i = m_new
            l_i = l_new

    # Store raw (un-normalized) partial state for this split. Softmax sink and
    # final normalization happen in the reduce kernel.
    pm_base = query_idx * pm_stride0 + split_id * pm_stride_s + head_offsets
    tl.store(part_m_ptr + pm_base, m_i, mask=head_mask)
    tl.store(part_l_ptr + pm_base, l_i, mask=head_mask)
    acc_base = (
        part_acc_ptr
        + query_idx * pa_stride0
        + split_id * pa_stride_s
        + head_offsets[:, None] * pa_stride_h
    )
    tl.store(
        acc_base + nope_offsets[None, :],
        acc_nope,
        mask=head_mask[:, None] & nope_mask[None, :],
    )
    tl.store(
        acc_base + NOPE_DIM + rope_offsets[None, :],
        acc_rope,
        mask=head_mask[:, None],
    )


@triton.jit
def _sparse_attn_decode_chunked_partial_loaded_tile(
    q_combined,
    cache_ptr,
    slot,
    valid,
    cache_stride0,
    scale: tl.constexpr,
    head_mask,
    m_i,
    l_i,
    acc_nope_0a,
    acc_nope_0b,
    acc_nope_1,
    acc_tail,
    BLOCK_SIZE: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IS_FNUZ: tl.constexpr,
    TRUST_EXTRA_CACHE_NAN_FREE: tl.constexpr,
):
    safe_slot = tl.where(valid, slot, 0)
    block_idx = safe_slot // BLOCK_SIZE
    pos_in_block = safe_slot % BLOCK_SIZE
    cache_block_ptr = cache_ptr + block_idx.to(tl.int64) * cache_stride0
    token_data_ptr = cache_block_ptr + pos_in_block * 576
    token_scale_ptr = cache_block_ptr + BLOCK_SIZE * 576 + pos_in_block * 8
    k_nope_0a = _load_fp8_ds_mla_nope_exact_chunk(
        token_data_ptr,
        token_scale_ptr,
        valid,
        0,
        128,
        BLOCK_K,
        IS_FNUZ,
    )
    k_nope_0b = _load_fp8_ds_mla_nope_exact_chunk(
        token_data_ptr,
        token_scale_ptr,
        valid,
        128,
        128,
        BLOCK_K,
        IS_FNUZ,
    )
    k_nope_1 = _load_fp8_ds_mla_nope_exact_chunk(
        token_data_ptr,
        token_scale_ptr,
        valid,
        256,
        128,
        BLOCK_K,
        IS_FNUZ,
    )
    k_tail = _load_fp8_ds_mla_tail128(
        token_data_ptr,
        token_scale_ptr,
        valid,
        NOPE_DIM,
        BLOCK_K,
        IS_FNUZ,
    )
    if not TRUST_EXTRA_CACHE_NAN_FREE:
        zero = tl.zeros((BLOCK_K, 128), dtype=tl.bfloat16)
        k_nope_0a = tl.where(k_nope_0a == k_nope_0a, k_nope_0a, zero)
        k_nope_0b = tl.where(k_nope_0b == k_nope_0b, k_nope_0b, zero)
        k_nope_1 = tl.where(k_nope_1 == k_nope_1, k_nope_1, zero)
        k_tail = tl.where(k_tail == k_tail, k_tail, zero)
    k_nope_0 = tl.cat(k_nope_0a, k_nope_0b, dim=1)
    k_tail_256 = tl.cat(k_nope_1, k_tail, dim=1)
    k_combined = tl.cat(k_nope_0, k_tail_256, dim=1)

    scores = tl.dot(q_combined, tl.trans(k_combined))
    scores *= scale * 1.4426950408889634
    scores = tl.where(
        head_mask[:, None] & valid[None, :],
        scores,
        -3.4028234663852886e38,
    )
    m_block = tl.max(scores, axis=1)
    m_new = tl.maximum(m_i, m_block)
    alpha = tl.exp2(m_i - m_new)
    p = tl.exp2(scores - m_new[:, None])
    p = tl.where(head_mask[:, None] & valid[None, :], p, 0.0)
    l_new = l_i * alpha + tl.sum(p, axis=1)
    p_bf16 = p.to(k_nope_0a.dtype)
    acc_nope_0a = acc_nope_0a * alpha[:, None] + tl.dot(p_bf16, k_nope_0a)
    acc_nope_0b = acc_nope_0b * alpha[:, None] + tl.dot(p_bf16, k_nope_0b)
    acc_nope_1 = acc_nope_1 * alpha[:, None] + tl.dot(p_bf16, k_nope_1)
    acc_tail = acc_tail * alpha[:, None] + tl.dot(p_bf16, k_tail)
    return (
        m_new,
        l_new,
        acc_nope_0a,
        acc_nope_0b,
        acc_nope_1,
        acc_tail,
    )


@triton.jit
def _sparse_attn_decode_chunked_partial_kernel(
    q_ptr,
    main_cache_ptr,
    main_indices_ptr,
    main_indptr_ptr,
    extra_cache_ptr,
    extra_indices_ptr,
    extra_indptr_ptr,
    part_m_ptr,
    part_l_ptr,
    part_acc_ptr,
    q_stride0: tl.constexpr,
    q_stride1: tl.constexpr,
    main_cache_stride0: tl.constexpr,
    extra_cache_stride0: tl.constexpr,
    main_num_rows,
    extra_num_rows,
    MAIN_BLOCK_SIZE: tl.constexpr,
    EXTRA_BLOCK_SIZE: tl.constexpr,
    scale: tl.constexpr,
    num_heads: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    IS_FNUZ_MAIN: tl.constexpr,
    IS_FNUZ_EXTRA: tl.constexpr,
    TRUST_EXTRA_CACHE_NAN_FREE: tl.constexpr,
    ADAPTIVE_SPLITS: tl.constexpr,
    ONE_WAVE_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    query_idx = tl.program_id(0)
    split_id = tl.program_id(1)
    pid_h = tl.program_id(2)

    tl.static_assert(NOPE_DIM == 448)
    tl.static_assert(ROPE_DIM == 64)

    head_offsets = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    if num_heads % BLOCK_H == 0:
        head_mask = tl.full((BLOCK_H,), True, tl.int1)
    else:
        head_mask = head_offsets < num_heads
    neg_large = -3.4028234663852886e38

    if ADAPTIVE_SPLITS:
        main_start = tl.load(main_indptr_ptr + query_idx)
        main_end = tl.load(main_indptr_ptr + query_idx + 1)
        main_len = main_end - main_start
        if HAS_EXTRA:
            extra_start = tl.load(extra_indptr_ptr + query_idx)
            extra_end = tl.load(extra_indptr_ptr + query_idx + 1)
            extra_len = extra_end - extra_start
        else:
            extra_start = 0
            extra_len = 0
        split4_span: tl.constexpr = 4 * BLOCK_K
        split4_iters = (main_len + split4_span - 1) // split4_span
        split4_iters += (extra_len + split4_span - 1) // split4_span
        use_four_splits = split4_iters <= 3
        work_splits = NUM_SPLITS
        if ONE_WAVE_SPLITS > 4 and ONE_WAVE_SPLITS < NUM_SPLITS:
            one_wave_span: tl.constexpr = ONE_WAVE_SPLITS * BLOCK_K
            one_wave_iters = (main_len + one_wave_span - 1) // one_wave_span
            one_wave_iters += (extra_len + one_wave_span - 1) // one_wave_span
            work_splits = tl.where(one_wave_iters <= 3, ONE_WAVE_SPLITS, work_splits)
        work_splits = tl.where(use_four_splits, 4, work_splits)
        if split_id >= work_splits:
            pm_base = (query_idx * NUM_SPLITS + split_id) * num_heads + head_offsets
            tl.store(part_m_ptr + pm_base, neg_large, mask=head_mask)
            tl.store(part_l_ptr + pm_base, 0.0, mask=head_mask)
            return
    else:
        work_splits = NUM_SPLITS

    nope_offsets_0a = tl.arange(0, 128)
    nope_offsets_0b = 128 + tl.arange(0, 128)
    nope_offsets_0 = tl.arange(0, 256)
    tail_offsets = 256 + tl.arange(0, 256)
    nope_offsets_1 = 256 + tl.arange(0, 128)
    tail_offsets_128 = 384 + tl.arange(0, 128)

    q_row_ptr = q_ptr + query_idx * q_stride0 + head_offsets[:, None] * q_stride1
    q_nope_0 = tl.load(
        q_row_ptr + nope_offsets_0[None, :],
        mask=head_mask[:, None],
        other=0.0,
    )
    q_tail = tl.load(
        q_row_ptr + tail_offsets[None, :],
        mask=head_mask[:, None],
        other=0.0,
    )
    q_combined = tl.cat(q_nope_0, q_tail, dim=1)

    m_i = tl.full((BLOCK_H,), neg_large, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc_nope_0a = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
    acc_nope_0b = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
    acc_nope_1 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
    acc_tail = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
    k_offsets = tl.arange(0, BLOCK_K)

    if not ADAPTIVE_SPLITS:
        main_start = tl.load(main_indptr_ptr + query_idx)
        main_end = tl.load(main_indptr_ptr + query_idx + 1)
        main_len = main_end - main_start
    main_chunk = (main_len + work_splits - 1) // work_splits
    main_lo = split_id * main_chunk
    main_hi = tl.minimum(main_lo + main_chunk, main_len)

    for k_start in tl.range(
        main_lo,
        main_hi,
        BLOCK_K,
        num_stages=NUM_STAGES,
    ):
        k_pos = k_start + k_offsets
        in_range = k_pos < main_hi
        slot = tl.load(main_indices_ptr + main_start + k_pos, mask=in_range, other=-1)
        valid = in_range & (slot >= 0) & (slot < main_num_rows)
        (
            m_i,
            l_i,
            acc_nope_0a,
            acc_nope_0b,
            acc_nope_1,
            acc_tail,
        ) = _sparse_attn_decode_chunked_partial_loaded_tile(
            q_combined,
            main_cache_ptr,
            slot,
            valid,
            main_cache_stride0,
            scale,
            head_mask,
            m_i,
            l_i,
            acc_nope_0a,
            acc_nope_0b,
            acc_nope_1,
            acc_tail,
            MAIN_BLOCK_SIZE,
            NOPE_DIM,
            BLOCK_K,
            IS_FNUZ_MAIN,
            False,
        )

    if HAS_EXTRA:
        if not ADAPTIVE_SPLITS:
            extra_start = tl.load(extra_indptr_ptr + query_idx)
            extra_end = tl.load(extra_indptr_ptr + query_idx + 1)
            extra_len = extra_end - extra_start
        extra_chunk = (extra_len + work_splits - 1) // work_splits
        extra_lo = split_id * extra_chunk
        extra_hi = tl.minimum(extra_lo + extra_chunk, extra_len)

        outer_block_k: tl.constexpr = 2 * BLOCK_K
        outer_k_offsets = tl.arange(0, outer_block_k)
        extra_hi_full = (
            extra_lo + ((extra_hi - extra_lo) // outer_block_k) * outer_block_k
        )
        for k_start in tl.range(
            extra_lo,
            extra_hi_full,
            outer_block_k,
            num_stages=NUM_STAGES,
        ):
            slot = tl.load(extra_indices_ptr + extra_start + k_start + outer_k_offsets)
            valid = (slot >= 0) & (slot < extra_num_rows)
            slot_pairs = tl.trans(tl.reshape(slot, (2, BLOCK_K)))
            valid_pairs = tl.trans(tl.reshape(valid, (2, BLOCK_K)))
            slot_lo, slot_hi = tl.split(slot_pairs)
            valid_lo, valid_hi = tl.split(valid_pairs)
            (
                m_i,
                l_i,
                acc_nope_0a,
                acc_nope_0b,
                acc_nope_1,
                acc_tail,
            ) = _sparse_attn_decode_chunked_partial_loaded_tile(
                q_combined,
                extra_cache_ptr,
                slot_lo,
                valid_lo,
                extra_cache_stride0,
                scale,
                head_mask,
                m_i,
                l_i,
                acc_nope_0a,
                acc_nope_0b,
                acc_nope_1,
                acc_tail,
                EXTRA_BLOCK_SIZE,
                NOPE_DIM,
                BLOCK_K,
                IS_FNUZ_EXTRA,
                TRUST_EXTRA_CACHE_NAN_FREE,
            )
            (
                m_i,
                l_i,
                acc_nope_0a,
                acc_nope_0b,
                acc_nope_1,
                acc_tail,
            ) = _sparse_attn_decode_chunked_partial_loaded_tile(
                q_combined,
                extra_cache_ptr,
                slot_hi,
                valid_hi,
                extra_cache_stride0,
                scale,
                head_mask,
                m_i,
                l_i,
                acc_nope_0a,
                acc_nope_0b,
                acc_nope_1,
                acc_tail,
                EXTRA_BLOCK_SIZE,
                NOPE_DIM,
                BLOCK_K,
                IS_FNUZ_EXTRA,
                TRUST_EXTRA_CACHE_NAN_FREE,
            )
        for tail_idx in tl.static_range(2):
            tail_start = extra_hi_full + tail_idx * BLOCK_K
            if tail_start < extra_hi:
                k_pos = tail_start + k_offsets
                in_range = k_pos < extra_hi
                slot = tl.load(
                    extra_indices_ptr + extra_start + k_pos,
                    mask=in_range,
                    other=-1,
                )
                valid = in_range & (slot >= 0) & (slot < extra_num_rows)
                (
                    m_i,
                    l_i,
                    acc_nope_0a,
                    acc_nope_0b,
                    acc_nope_1,
                    acc_tail,
                ) = _sparse_attn_decode_chunked_partial_loaded_tile(
                    q_combined,
                    extra_cache_ptr,
                    slot,
                    valid,
                    extra_cache_stride0,
                    scale,
                    head_mask,
                    m_i,
                    l_i,
                    acc_nope_0a,
                    acc_nope_0b,
                    acc_nope_1,
                    acc_tail,
                    EXTRA_BLOCK_SIZE,
                    NOPE_DIM,
                    BLOCK_K,
                    IS_FNUZ_EXTRA,
                    TRUST_EXTRA_CACHE_NAN_FREE,
                )

    pm_base = (query_idx * NUM_SPLITS + split_id) * num_heads + head_offsets
    m_store = tl.where(l_i > 0.0, m_i * 0.6931471805599453, neg_large)
    tl.store(part_m_ptr + pm_base, m_store, mask=head_mask)
    tl.store(part_l_ptr + pm_base, l_i, mask=head_mask)
    acc_base = part_acc_ptr + (
        (query_idx * NUM_SPLITS + split_id) * num_heads + head_offsets[:, None]
    ) * (NOPE_DIM + ROPE_DIM)
    tl.store(
        acc_base + nope_offsets_0a[None, :],
        acc_nope_0a,
        mask=head_mask[:, None],
    )
    tl.store(
        acc_base + nope_offsets_0b[None, :],
        acc_nope_0b,
        mask=head_mask[:, None],
    )
    tl.store(
        acc_base + nope_offsets_1[None, :],
        acc_nope_1,
        mask=head_mask[:, None],
    )
    tl.store(
        acc_base + tail_offsets_128[None, :],
        acc_tail,
        mask=head_mask[:, None],
    )


@triton.jit
def _mxfp8_scale_bits(amax):
    """Biased E8M0 exponent that puts `amax` at the top of the e4m3 range.

    Same rounding as `mxfp8_e4m3_quantize`, so the output is bit-identical to
    quantizing the tensor there.
    """
    amax = tl.maximum(amax, 1.1754943508222875e-38)
    bits = tl.ceil(tl.log2(amax / 448.0)) + 127.0
    return tl.minimum(tl.maximum(bits, 0.0), 254.0)


@triton.jit
def mxfp8_quantize_rows(x, ROWS: tl.constexpr, COLS: tl.constexpr):
    """MXFP8-quantize `x` [ROWS, COLS] in registers, one scale per 32 lanes.

    Returns the rescaled fp32 values (to be cast to e4m3 on store) and the
    [ROWS, COLS // 32] biased E8M0 exponents.
    """
    blocks = tl.reshape(x, (ROWS, COLS // 32, 32))
    bits = _mxfp8_scale_bits(tl.max(tl.abs(blocks), axis=2))
    # Multiply by the reciprocal: a divisor of 2**-127 would be subnormal and
    # flush to zero, turning an all-zero block into NaN.
    q = blocks * tl.exp2(127.0 - bits)[:, :, None]
    return tl.reshape(q, (ROWS, COLS)), bits


@triton.jit
def _sparse_attn_decode_reduce_kernel(
    part_m_ptr,
    part_l_ptr,
    part_acc_ptr,
    attn_sink_ptr,
    out_ptr,
    pos_ptr,
    cos_sin_ptr,
    out_scale_ptr,
    out_stride0,
    out_stride1,
    os_stride0,
    os_stride1,
    pm_stride0,
    pm_stride_s,
    pa_stride0,
    pa_stride_s,
    pa_stride_h,
    cs_stride,
    num_heads,
    HAS_ATTN_SINK: tl.constexpr,
    ADAPTIVE_SPLITS: tl.constexpr,
    COMB_DIM: tl.constexpr,
    COMB_BLOCK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SPLITS_PAD: tl.constexpr,
    FUSE_INV_ROPE: tl.constexpr,
    NOPE: tl.constexpr,
    HALF: tl.constexpr,
    QUANT_OUT: tl.constexpr,
):
    query_idx = tl.program_id(0)
    pid_h = tl.program_id(1)

    head_offsets = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    head_mask = head_offsets < num_heads
    tl.static_assert(
        COMB_BLOCK == COMB_DIM or not (FUSE_INV_ROPE or QUANT_OUT),
        "fused inv-RoPE/MXFP8 epilogues need a power-of-two COMB_DIM",
    )

    comb_offsets = tl.arange(0, COMB_BLOCK)

    # Preserve existing codegen for power-of-two widths.
    if COMB_BLOCK == COMB_DIM:
        comb_mask = tl.full([COMB_BLOCK], True, tl.int1)
    else:
        comb_mask = comb_offsets < COMB_DIM
    # SPLITS_PAD is NUM_SPLITS rounded up to a power of two so the parallel
    # split-axis load is a legal arange for any split count; padding lanes are
    # masked off.
    split_offsets = tl.arange(0, SPLITS_PAD)
    split_mask = split_offsets < NUM_SPLITS

    neg_large = -3.4028234663852886e38

    # Phase 1: load every split's running max/sum at once and reduce the max
    # in parallel (tl.max over the split axis) instead of walking the splits
    # serially. This breaks the long online-softmax dependency chain that made
    # the reduce latency-bound.
    load_mask = split_mask[:, None] & head_mask[None, :]
    pm_split = (
        part_m_ptr
        + query_idx * pm_stride0
        + split_offsets[:, None] * pm_stride_s
        + head_offsets[None, :]
    )
    m_all = tl.load(pm_split, mask=load_mask, other=neg_large)  # [S, H]
    l_all = tl.load(
        part_l_ptr
        + query_idx * pm_stride0
        + split_offsets[:, None] * pm_stride_s
        + head_offsets[None, :],
        mask=load_mask,
        other=0.0,
    )

    m_comb = tl.max(m_all, axis=0)  # [H]
    if HAS_ATTN_SINK:
        sink = tl.load(
            attn_sink_ptr + head_offsets, mask=head_mask, other=neg_large
        ).to(tl.float32)
        m_final = tl.maximum(m_comb, sink)
    else:
        m_final = m_comb

    w_all = tl.exp(m_all - m_final[None, :])  # [S, H]
    w_all = tl.where(load_mask, w_all, 0.0)
    l_final = tl.sum(w_all * l_all, axis=0)  # [H]
    if HAS_ATTN_SINK:
        l_final = l_final + tl.exp(sink - m_final)
    denom = tl.maximum(l_final, 1.0e-30)

    # Phase 2: weighted sum of the per-split accumulators. The combine weight
    # for each split only depends on the (already known) global max, so the
    # acc loads carry no cross-split dependency and the compiler can pipeline
    # them; only the cheap FMA into `acc` is loop-carried.
    acc = tl.zeros((BLOCK_H, COMB_BLOCK), dtype=tl.float32)
    for s in tl.static_range(NUM_SPLITS):
        m_s = tl.load(
            part_m_ptr + query_idx * pm_stride0 + s * pm_stride_s + head_offsets,
            mask=head_mask,
            other=neg_large,
        )
        w_s = tl.exp(m_s - m_final)
        if ADAPTIVE_SPLITS:
            active_split = m_s > neg_large
            w_s = tl.where(head_mask & active_split, w_s, 0.0)
        acc_base = (
            part_acc_ptr
            + query_idx * pa_stride0
            + s * pa_stride_s
            + head_offsets[:, None] * pa_stride_h
        )
        if ADAPTIVE_SPLITS:
            acc_s = tl.load(
                acc_base + comb_offsets[None, :],
                mask=head_mask[:, None] & active_split[:, None] & comb_mask[None, :],
                other=0.0,
            )
        else:
            acc_s = tl.load(
                acc_base + comb_offsets[None, :],
                mask=head_mask[:, None] & comb_mask[None, :],
                other=0.0,
            )
        acc += w_s[:, None] * acc_s

    out = tl.where(l_final[:, None] > 0.0, acc / denom[:, None], 0.0)

    if FUSE_INV_ROPE:
        # Inverse GPT-J RoPE on the trailing rope lanes, straight out of the
        # combine registers: out_even = a*cos + b*sin, out_odd = b*cos - a*sin.
        # NoPE lanes take cos=1/sin=0 so one expression covers the whole row
        # and the o_proj rotation pass disappears for these tokens.
        pos = tl.load(pos_ptr + query_idx).to(tl.int64)
        pair_idx = tl.arange(0, COMB_DIM // 2) - (NOPE // 2)
        is_rope = pair_idx >= 0
        k = tl.where(is_rope, pair_idx, 0)
        cos = tl.where(is_rope, tl.load(cos_sin_ptr + pos * cs_stride + k), 1.0)
        sin = tl.where(is_rope, tl.load(cos_sin_ptr + pos * cs_stride + HALF + k), 0.0)
        even, odd = tl.split(tl.reshape(out, (BLOCK_H, COMB_DIM // 2, 2)))
        out = tl.reshape(
            tl.join(
                even * cos[None, :] + odd * sin[None, :],
                odd * cos[None, :] - even * sin[None, :],
            ),
            (BLOCK_H, COMB_DIM),
        )

    out_row_ptr = (
        out_ptr + query_idx * out_stride0 + head_offsets[:, None] * out_stride1
    )
    if QUANT_OUT:
        # Emit wo_a's MXFP8 input directly instead of a bf16 row that a
        # separate pass would read back to quantize.
        out, scale_bits = mxfp8_quantize_rows(out, BLOCK_H, COMB_DIM)
        scale_offsets = tl.arange(0, COMB_DIM // 32)
        tl.store(
            out_scale_ptr
            + query_idx * os_stride0
            + head_offsets[:, None] * os_stride1
            + scale_offsets[None, :],
            scale_bits.to(tl.uint8),
            mask=head_mask[:, None],
        )
    tl.store(
        out_row_ptr + comb_offsets[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=head_mask[:, None] & comb_mask[None, :],
    )


def _rocm_sparse_attn_prefill_ragged_triton(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    indptr: torch.Tensor,
    scale: float,
    attn_sink: torch.Tensor | None,
    nope_head_dim: int,
    rope_head_dim: int,
    out: torch.Tensor | None = None,
    is_mxfp4: bool = False,
) -> torch.Tensor:
    assert q.ndim == 3, f"expected q=[sq,h,d], got {q.shape}"
    assert kv.ndim == 2, f"expected kv=[skv,d], got {kv.shape}"
    assert indices.ndim == 1, f"expected indices=[nnz], got {indices.shape}"
    assert indptr.ndim == 1, f"expected indptr=[sq+1], got {indptr.shape}"
    assert not q.is_cpu and not kv.is_cpu and not indices.is_cpu and not indptr.is_cpu

    indices = _as_int32_contiguous_1d(indices)
    indptr = _as_int32_contiguous_1d(indptr)
    has_attn_sink = attn_sink is not None
    if attn_sink is None:
        attn_sink = torch.empty(1, device=q.device, dtype=torch.float32)
    else:
        attn_sink = attn_sink.contiguous()

    num_queries, num_heads, head_dim = q.shape
    assert indptr.numel() == num_queries + 1, (
        f"expected indptr shape [{num_queries + 1}], got {indptr.shape}"
    )
    _validate_sparse_dims(
        head_dim,
        nope_head_dim,
        rope_head_dim,
        "_rocm_sparse_attn_prefill_ragged_triton",
    )

    block_h = 16
    block_d = triton.next_power_of_2(head_dim)
    block_k = 16 if head_dim >= 256 else 32
    num_warps = 4
    if out is None:
        out = torch.empty_like(q)
    else:
        assert out.shape[:2] == q.shape[:2], (
            f"expected out=[{num_queries},{num_heads},*], got {out.shape}"
        )
        assert out.shape[-1] in (nope_head_dim, head_dim), (
            f"expected out width {nope_head_dim} or {head_dim}, got {out.shape[-1]}"
        )
    _sparse_attn_prefill_ragged_kernel[(num_queries, triton.cdiv(num_heads, block_h))](
        q,
        kv,
        indices,
        indptr,
        attn_sink,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        kv.stride(0),
        kv.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        num_heads,
        head_dim,
        kv.shape[0],
        float(scale),
        HAS_ATTN_SINK=has_attn_sink,
        IS_MXFP4=is_mxfp4,
        OUT_DV=out.shape[-1],
        BLOCK_H=block_h,
        BLOCK_D=block_d,
        BLOCK_K=block_k,
        num_warps=num_warps,
    )
    return out


def _rocm_sparse_attn_prefill_triton(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    attn_sink: torch.Tensor | None,
    nope_head_dim: int,
    rope_head_dim: int,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    is_mxfp4: bool = False,
) -> torch.Tensor:
    ragged_indices, ragged_indptr = build_ragged_indices_from_dense(
        indices,
        topk_length
        if topk_length is not None
        else (indices >= 0).sum(dim=-1, dtype=torch.int32),
        num_rows=kv.shape[0],
    )
    return _rocm_sparse_attn_prefill_ragged_triton(
        q=q,
        kv=kv,
        indices=ragged_indices,
        indptr=ragged_indptr,
        scale=scale,
        attn_sink=attn_sink,
        nope_head_dim=nope_head_dim,
        rope_head_dim=rope_head_dim,
        out=out,
        is_mxfp4=is_mxfp4,
    )


def _can_use_aiter_sparse_prefill_opus(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor | None,
    output: torch.Tensor,
    on_gfx950: bool = _ON_GFX950,
) -> bool:
    return (
        on_gfx950
        and q.shape[0] >= _GFX950_AITER_SPARSE_PREFILL_OPUS_MIN_QUERIES
        and q.is_cuda
        and output.shape == q.shape
        and kv.shape[-1] == q.shape[-1]
        and q.dtype in (torch.bfloat16, torch.float16)
        and kv.dtype == q.dtype
        and output.dtype == q.dtype
        and kv.device == q.device
        and output.device == q.device
        and q.stride(-1) == 1
        and kv.stride(-1) == 1
        and output.stride() == q.stride()
        and attn_sink is not None
        and attn_sink.shape == (q.shape[1],)
        and attn_sink.dtype == torch.float32
        and attn_sink.device == q.device
    )


def _rocm_sparse_attn_prefill_ragged_aiter_opus(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    indptr: torch.Tensor,
    scale: float,
    attn_sink: torch.Tensor,
    output: torch.Tensor,
) -> bool:
    pa_sparse_prefill_opus = _get_aiter_sparse_prefill_opus()
    if pa_sparse_prefill_opus is None:
        return False

    indices = _as_int32_contiguous_1d(indices)
    indptr = _as_int32_contiguous_1d(indptr)
    empty_indices = indices[:0]
    empty_indptr = torch.zeros_like(indptr)
    pa_sparse_prefill_opus(
        q,
        kv,
        indices,
        indptr,
        kv[:1],
        empty_indices,
        empty_indptr,
        attn_sink.contiguous(),
        float(scale),
        out=output,
    )
    return True


def _rocm_sparse_attn_prefill_aiter(
    pa_prefill_sparse: Callable[..., torch.Tensor],
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    indptr: torch.Tensor,
    scale: float,
    attn_sink: torch.Tensor | None,
    output: torch.Tensor,
) -> None:
    """gfx942 path. One KV pool; the extend sources stay unset."""
    logger.info_once("Using AITER pa_prefill_sparse for sparse MLA prefill on gfx942")
    indices = _as_int32_contiguous_1d(indices)
    indptr = _as_int32_contiguous_1d(indptr)
    inplace = (
        output.shape == q.shape and output.dtype == q.dtype and output.is_contiguous()
    )
    written = pa_prefill_sparse(
        q,
        kv,
        indices,
        indptr,
        None,
        None,
        None,
        attn_sink,
        float(scale),
        out=output if inplace else None,
    )
    if written.data_ptr() != output.data_ptr():
        output.copy_(written[..., : output.shape[-1]])


def _decode_partial_iters(
    avg_main_len: float, avg_extra_len: float, splits: int, block_k: int
) -> int:
    """BLOCK_K iterations one partial workgroup walks for `splits` splits.

    Each split processes `ceil(seg_len / splits)` tokens of a segment, walked
    `BLOCK_K` at a time, and the main/extra segments are handled separately.
    """
    main_iters = (
        math.ceil(math.ceil(avg_main_len / splits) / block_k) if avg_main_len > 0 else 0
    )
    extra_iters = (
        math.ceil(math.ceil(avg_extra_len / splits) / block_k)
        if avg_extra_len > 0
        else 0
    )
    return main_iters + extra_iters


def _decode_num_splits(
    num_queries: int,
    heads_blocks: int,
    avg_main_len: float = 0.0,
    avg_extra_len: float = 0.0,
    block_k: int = 32,
) -> int:
    """Pick a flash-decode split count to keep the GPU busy across batch sizes.

    Decode launches only `num_queries * heads_blocks` workgroups otherwise,
    which severely under-fills the device for the low-concurrency regime that
    dominates latency. Splitting the KV sequence adds parallelism.

    We model the relative partial-kernel latency for a given split count `s`
    as `waves * (1/s + mu)` where `waves = ceil(base * s / CU)` and `mu`
    is a small per-wave overhead penalty:

      - `waves / s` captures the partial compute: each wave walks roughly
        `total_tokens / s` tokens and there are `waves` of them, so dividing
        by `s` makes more splits cheaper *until* they spill into extra waves.
      - `mu * waves` charges per-wave launch/tail overhead so we do not
        over-split into many mostly-idle waves (e.g. batch 224 on 256 CUs is
        best left at 1 split rather than 8 splits across 7 waves).

    The minimiser naturally prefers split counts that pack the device into full
    waves (`base * s` near a multiple of `CU`) and falls back to 1 split
    once the batch already fills the device. Ties favour the smaller split
    count (less reduce work).

    Finally we "snap down" the chosen split count to the smallest value that
    yields the same wave count *and* the same per-workgroup BLOCK_K iteration
    count. Because latency tracks iteration count (not raw token count), extra
    splits that do not lower the iteration count add only reduce/HBM overhead
    for no parallelism gain (e.g. batch 24: s8 and s10 both walk 4 extra iters
    in one wave, so s8 is strictly better). Snapping needs the average segment
    lengths, which the caller derives sync-free from the ragged index sizes.
    """
    base = max(1, num_queries * heads_blocks)
    # Target ~1 workgroup per CU: enough to fill the device while keeping the
    # reduce cost (which grows with split count) small. Tuned on gfx950.
    cu = max(1, _decode_cu_count())
    # Per-wave overhead penalty: higher values discourage split counts that
    # spill into extra GPU waves. Tuned on gfx950.
    mu = 0.04
    best_splits = 1
    best_cost = None
    # Search up to 16 splits; beyond that the reduce/HBM overhead dominates.
    for splits in range(1, 17):
        waves = (base * splits + cu - 1) // cu
        cost = waves * (1.0 / splits + mu)
        if best_cost is None or cost < best_cost - 1e-9:
            best_splits = splits
            best_cost = cost

    if best_splits > 1 and (avg_main_len > 0 or avg_extra_len > 0):
        target_waves = (base * best_splits + cu - 1) // cu
        target_iters = _decode_partial_iters(
            avg_main_len, avg_extra_len, best_splits, block_k
        )
        for splits in range(1, best_splits):
            waves = (base * splits + cu - 1) // cu
            iters = _decode_partial_iters(avg_main_len, avg_extra_len, splits, block_k)
            if waves == target_waves and iters == target_iters:
                best_splits = splits
                break
    return best_splits


def _decode_gfx950_num_splits(
    num_queries: int,
    heads_blocks: int,
    avg_main_len: float = 0.0,
    avg_extra_len: float = 0.0,
    block_k: int = 32,
) -> int:
    base = max(1, num_queries * heads_blocks)
    cu = max(1, _decode_cu_count())
    target_workgroups = 2 * cu
    num_splits = min(
        32,
        max(
            1,
            math.ceil(target_workgroups / base),
        ),
    )
    if (
        base >= 16
        and num_splits > 4
        and _decode_partial_iters(avg_main_len, avg_extra_len, 4, block_k) <= 3
    ):
        return 4
    if 16 <= base < 64:
        one_wave_splits = max(1, cu // base)
        one_wave_iters = _decode_partial_iters(
            avg_main_len, avg_extra_len, one_wave_splits, block_k
        )
        target_waves = 1 if one_wave_iters <= 9 else 2
        num_splits = min(num_splits, max(1, target_waves * cu // base))
    if base >= 16 and num_splits > 1:
        target_waves = (base * num_splits + cu - 1) // cu
        target_iters = _decode_partial_iters(
            avg_main_len, avg_extra_len, num_splits, block_k
        )
        for splits in range(1, num_splits):
            waves = (base * splits + cu - 1) // cu
            iters = _decode_partial_iters(avg_main_len, avg_extra_len, splits, block_k)
            if waves == target_waves and iters == target_iters:
                return splits
    return num_splits


# Empirically single-pass bf16 decode is faster than split-K below this number of
# selected slots per query, so we do not split.
_SPARSE_DECODE_BF16_MIN_SPLIT_LEN = 512
_SPARSE_DECODE_BF16_BLOCK_H = 16
_SPARSE_DECODE_BF16_BLOCK_K = 32


def rocm_sparse_decode_bf16_num_splits(
    num_queries: int, num_heads: int, sparse_len: int
) -> int:
    """Number or kv splits in splitK for the sparse bf16 decode, or 1 for single-pass.

    Args:
        num_queries: Decode rows in the batch.
        num_heads: Query heads per row.
        sparse_len: Longest selected KV run any decode row can walk.

    Returns:
        The split count, or 1 when the caller should use the single-pass kernel.

    """
    if sparse_len < _SPARSE_DECODE_BF16_MIN_SPLIT_LEN:
        return 1
    block_k = _SPARSE_DECODE_BF16_BLOCK_K
    heads_blocks = triton.cdiv(num_heads, _SPARSE_DECODE_BF16_BLOCK_H)
    select = _decode_gfx950_num_splits if _ON_GFX950 else _decode_num_splits
    num_splits = select(num_queries, heads_blocks, sparse_len, 0.0, block_k)
    # Number of splits cannot exceed the available k tiles
    return max(1, min(num_splits, math.ceil(sparse_len / block_k)))


def _rocm_sparse_attn_decode_ragged_bf16_triton(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    indptr: torch.Tensor,
    scale: float,
    attn_sink: torch.Tensor | None,
    nope_head_dim: int,
    rope_head_dim: int,
    num_splits: int,
    out: torch.Tensor | None = None,
    is_mxfp4: bool = False,
) -> torch.Tensor:
    """Split-K decode over an bf16 ragged KV cache.

    Partitions each query's selected tokens across different workgroups and combines
    the partials through reduction.

    Args:
        q: Queries laid out as `[sq, h, d]`.
        kv: Unquantized KV rows laid out as `[skv, d]`.
        indices: Flattened per-query KV slots.
        indptr: Segment offsets into `indices`, `[sq + 1]`.
        scale: Softmax scale.
        attn_sink: Optional per-head sink logits.
        nope_head_dim: NoPE width of `d`.
        rope_head_dim: RoPE width of `d`.
        num_splits: Number of KV splits per query.
        out: Optional destination with `d` trailing elements.
        is_mxfp4: `kv` holds packed `mxfp4_mla` rows instead of bf16.

    Returns:
        The attention output, `out` when provided.

    """
    assert q.ndim == 3, f"expected q=[sq,h,d], got {q.shape}"
    assert kv.ndim == 2, f"expected kv=[skv,d], got {kv.shape}"
    assert indices.ndim == 1, f"expected indices=[nnz], got {indices.shape}"
    assert indptr.ndim == 1, f"expected indptr=[sq+1], got {indptr.shape}"
    assert not q.is_cpu and not kv.is_cpu and not indices.is_cpu and not indptr.is_cpu

    indices = _as_int32_contiguous_1d(indices)
    indptr = _as_int32_contiguous_1d(indptr)
    has_attn_sink = attn_sink is not None
    if attn_sink is None:
        attn_sink = torch.empty(1, device=q.device, dtype=torch.float32)
    else:
        attn_sink = attn_sink.contiguous()

    num_queries, num_heads, head_dim = q.shape
    assert indptr.numel() == num_queries + 1, (
        f"expected indptr shape [{num_queries + 1}], got {indptr.shape}"
    )
    _validate_sparse_dims(
        head_dim,
        nope_head_dim,
        rope_head_dim,
        "_rocm_sparse_attn_decode_ragged_bf16_triton",
    )
    if out is None:
        out = torch.empty_like(q)
    assert out.shape[-1] == head_dim, (
        f"expected out trailing dim {head_dim}, got {out.shape[-1]}"
    )

    block_h = _SPARSE_DECODE_BF16_BLOCK_H
    block_d = triton.next_power_of_2(head_dim)
    block_k = _SPARSE_DECODE_BF16_BLOCK_K
    heads_blocks = triton.cdiv(num_heads, block_h)
    comb_dim = nope_head_dim + rope_head_dim

    part_m = torch.empty(
        (num_queries, num_splits, num_heads), dtype=torch.float32, device=q.device
    )
    part_l = torch.empty_like(part_m)
    part_acc = torch.empty(
        (num_queries, num_splits, num_heads, comb_dim),
        dtype=torch.float32,
        device=q.device,
    )

    _sparse_attn_decode_ragged_bf16_partial_kernel[
        (num_queries, num_splits, heads_blocks)
    ](
        q,
        kv,
        indices,
        indptr,
        part_m,
        part_l,
        part_acc,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        kv.stride(0),
        kv.stride(1),
        part_m.stride(0),
        part_m.stride(1),
        part_acc.stride(0),
        part_acc.stride(1),
        part_acc.stride(2),
        num_heads,
        head_dim,
        kv.shape[0],
        float(scale),
        IS_MXFP4=is_mxfp4,
        BLOCK_H=block_h,
        BLOCK_D=block_d,
        BLOCK_K=block_k,
        NUM_SPLITS=num_splits,
        num_warps=4,
    )

    _sparse_attn_decode_reduce_kernel[(num_queries, num_heads)](
        part_m,
        part_l,
        part_acc,
        attn_sink,
        out,
        None,
        None,
        None,
        out.stride(0),
        out.stride(1),
        0,
        head_dim // 32,
        part_m.stride(0),
        part_m.stride(1),
        part_acc.stride(0),
        part_acc.stride(1),
        part_acc.stride(2),
        0,
        num_heads,
        HAS_ATTN_SINK=has_attn_sink,
        ADAPTIVE_SPLITS=False,
        COMB_DIM=comb_dim,
        COMB_BLOCK=triton.next_power_of_2(comb_dim),
        BLOCK_H=1,
        NUM_SPLITS=num_splits,
        SPLITS_PAD=triton.next_power_of_2(num_splits),
        FUSE_INV_ROPE=False,
        NOPE=nope_head_dim,
        HALF=rope_head_dim // 2,
        QUANT_OUT=False,
        num_warps=4,
    )
    return out


def _rocm_sparse_attn_decode_ragged_triton(
    q: torch.Tensor,
    main_cache: torch.Tensor,
    main_indices: torch.Tensor,
    main_indptr: torch.Tensor,
    scale: float,
    attn_sink: torch.Tensor | None,
    nope_head_dim: int,
    rope_head_dim: int,
    extra_cache: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_indptr: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    extra_cache_nan_free: bool = False,
    adaptive_splits: bool = False,
    inv_rope_positions: torch.Tensor | None = None,
    inv_rope_cos_sin_cache: torch.Tensor | None = None,
    out_mxfp8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Split-K sparse decode; returns the attention output.

    With `out_mxfp8 = (data, scale)` the reduce writes MXFP8 instead of
    bf16: `data` is [b, h * d] e4m3 and `scale` [b, h * d // 32] E8M0, and
    `data` viewed as [b, h, d] is returned.
    """
    assert q.ndim == 3, f"expected q=[b,h,d], got {q.shape}"
    assert main_cache.ndim == 3, (
        f"expected main_cache=[blocks,block,bytes], got {main_cache.shape}"
    )
    assert main_indices.ndim == 1, (
        f"expected main_indices=[nnz], got {main_indices.shape}"
    )
    assert main_indptr.ndim == 1, f"expected main_indptr=[b+1], got {main_indptr.shape}"
    assert (
        not q.is_cpu
        and not main_cache.is_cpu
        and not main_indices.is_cpu
        and not main_indptr.is_cpu
    )

    main_indices = _as_int32_contiguous_1d(main_indices)
    main_indptr = _as_int32_contiguous_1d(main_indptr)
    has_attn_sink = attn_sink is not None
    if attn_sink is None:
        attn_sink = torch.empty(1, device=q.device, dtype=torch.float32)
    else:
        attn_sink = attn_sink.contiguous()

    num_queries, num_heads, head_dim = q.shape
    assert main_indptr.numel() == num_queries + 1, (
        f"expected main_indptr shape [{num_queries + 1}], got {main_indptr.shape}"
    )
    _validate_dsv4_sparse_dims(
        head_dim,
        nope_head_dim,
        rope_head_dim,
        "_rocm_sparse_attn_decode_ragged_triton",
    )

    has_extra = (
        extra_cache is not None
        and extra_indices is not None
        and extra_indptr is not None
    )
    assert not extra_cache_nan_free or (_ON_GFX950 and has_extra), (
        "extra_cache_nan_free requires a gfx950 compressed cache with trusted "
        "canonical-writer provenance"
    )
    if has_extra:
        assert extra_cache is not None
        assert extra_indices is not None
        assert extra_indptr is not None
        assert extra_indices.ndim == 1, (
            f"expected extra_indices=[nnz], got {extra_indices.shape}"
        )
        assert extra_indptr.ndim == 1, (
            f"expected extra_indptr=[b+1], got {extra_indptr.shape}"
        )
        extra_indices = _as_int32_contiguous_1d(extra_indices)
        extra_indptr = _as_int32_contiguous_1d(extra_indptr)
        assert extra_indptr.numel() == num_queries + 1, (
            f"expected extra_indptr shape [{num_queries + 1}], got {extra_indptr.shape}"
        )
    else:
        extra_cache = main_cache
        extra_indices = torch.empty(0, device=q.device, dtype=torch.int32)
        extra_indptr = torch.zeros(num_queries + 1, device=q.device, dtype=torch.int32)

    out_scale = None
    if out_mxfp8 is not None:
        assert out is None, "out and out_mxfp8 are mutually exclusive"
        assert _ON_GFX950, "the MXFP8 reduce epilogue is gfx950-only"
        assert inv_rope_positions is not None, (
            "the MXFP8 output feeds wo_a, so it must be inverse-RoPE'd first"
        )
        out_data, out_scale = out_mxfp8
        assert out_data.dtype == torch.float8_e4m3fn and out_scale.dtype == (
            torch.uint8
        ), f"expected e4m3/uint8 MXFP8 buffers, got {out_data.dtype}/{out_scale.dtype}"
        assert out_data.shape == (num_queries, num_heads * head_dim), (
            f"expected MXFP8 data [{num_queries}, {num_heads * head_dim}], "
            f"got {tuple(out_data.shape)}"
        )
        assert out_scale.shape == (num_queries, num_heads * head_dim // 32), (
            f"expected MXFP8 scale [{num_queries}, {num_heads * head_dim // 32}], "
            f"got {tuple(out_scale.shape)}"
        )
        assert out_data.stride(-1) == 1 and out_scale.stride(-1) == 1
        out = out_data.view(num_queries, num_heads, head_dim)
    elif out is None:
        out = torch.empty_like(q, dtype=torch.bfloat16)
    else:
        assert out.shape == q.shape, f"expected out shape {q.shape}, got {out.shape}"
        assert out.device == q.device, (
            f"expected out on device {q.device}, got {out.device}"
        )
        assert out.dtype == torch.bfloat16, (
            f"expected out dtype {torch.bfloat16}, got {out.dtype}"
        )
    # On gfx942 one workgroup covers 32 heads when the head count allows, so a
    # KV tile is loaded once, not once per 16 heads.
    gfx942_packed = _ON_GFX942 and num_heads % 32 == 0
    if gfx942_packed:
        block_h = 32
        block_k = 16
    else:
        block_h = 16
        block_k = 32  # KV tokens walked per split-K iteration. Tuned on gfx950.
    heads_blocks = triton.cdiv(num_heads, block_h)
    nope_block = triton.next_power_of_2(nope_head_dim)
    comb_dim = nope_head_dim + rope_head_dim
    is_fnuz = current_platform.is_fp8_fnuz()

    if not (_ON_GFX942 or _ON_GFX950):  # Fallback path for un-tuned architectures.
        block_k = 16 if head_dim >= 256 else 32
        _sparse_attn_decode_ragged_kernel[(num_queries, heads_blocks)](
            q,
            main_cache,
            main_indices,
            main_indptr,
            extra_cache,
            extra_indices,
            extra_indptr,
            attn_sink,
            out,
            q.stride(0),
            q.stride(1),
            out.stride(0),
            out.stride(1),
            main_cache.stride(0),
            extra_cache.stride(0),
            main_cache.shape[0] * main_cache.shape[1],
            extra_cache.shape[0] * extra_cache.shape[1],
            main_cache.shape[1],
            extra_cache.shape[1],
            scale,
            num_heads,
            HAS_ATTN_SINK=has_attn_sink,
            HAS_EXTRA=has_extra,
            NOPE_DIM=nope_head_dim,
            NOPE_BLOCK=nope_block,
            ROPE_DIM=rope_head_dim,
            IS_FNUZ_MAIN=is_fnuz,
            IS_FNUZ_EXTRA=False,
            BLOCK_H=block_h,
            BLOCK_K=block_k,
            num_warps=8,
        )
        return out

    if _ON_GFX950:
        inv_q = 1.0 / max(1, num_queries)
        avg_main_len = main_indices.numel() * inv_q
        avg_extra_len = (extra_indices.numel() * inv_q) if has_extra else 0.0
        num_splits = _decode_gfx950_num_splits(
            num_queries,
            heads_blocks,
            avg_main_len,
            avg_extra_len,
            block_k,
        )
    else:
        # Average per-query segment lengths, read sync-free from the ragged
        # index sizes, let the split heuristic avoid over-splitting.
        inv_q = 1.0 / max(1, num_queries)
        avg_main_len = main_indices.numel() * inv_q
        avg_extra_len = (extra_indices.numel() * inv_q) if has_extra else 0.0
        num_splits = _decode_num_splits(
            num_queries, heads_blocks, avg_main_len, avg_extra_len, block_k
        )

    base_workgroups = num_queries * heads_blocks
    adaptive_splits = (
        _ON_GFX950 and adaptive_splits and base_workgroups >= 16 and num_splits > 4
    )
    one_wave_splits = (
        max(1, _decode_cu_count() // base_workgroups)
        if adaptive_splits and 16 <= base_workgroups < 64
        else num_splits
    )

    part_m = torch.empty(
        (num_queries, num_splits, num_heads), dtype=torch.float32, device=q.device
    )
    part_l = torch.empty_like(part_m)
    part_acc = torch.empty(
        (num_queries, num_splits, num_heads, comb_dim),
        dtype=torch.float32,
        device=q.device,
    )

    if _ON_GFX950 or gfx942_packed:
        _sparse_attn_decode_chunked_partial_kernel[
            (num_queries, num_splits, heads_blocks)
        ](
            q,
            main_cache,
            main_indices,
            main_indptr,
            extra_cache,
            extra_indices,
            extra_indptr,
            part_m,
            part_l,
            part_acc,
            q.stride(0),
            q.stride(1),
            main_cache.stride(0),
            extra_cache.stride(0),
            main_cache.shape[0] * main_cache.shape[1],
            extra_cache.shape[0] * extra_cache.shape[1],
            main_cache.shape[1],
            extra_cache.shape[1],
            scale,
            num_heads,
            HAS_EXTRA=has_extra,
            NOPE_DIM=nope_head_dim,
            ROPE_DIM=rope_head_dim,
            IS_FNUZ_MAIN=is_fnuz,
            IS_FNUZ_EXTRA=False,
            TRUST_EXTRA_CACHE_NAN_FREE=extra_cache_nan_free,
            ADAPTIVE_SPLITS=adaptive_splits,
            ONE_WAVE_SPLITS=one_wave_splits,
            BLOCK_H=block_h,
            BLOCK_K=block_k,
            NUM_SPLITS=num_splits,
            NUM_STAGES=1,
            num_warps=8 if gfx942_packed else 4,
            waves_per_eu=0,
        )
    else:
        _sparse_attn_decode_partial_kernel[(num_queries, num_splits, heads_blocks)](
            q,
            main_cache,
            main_indices,
            main_indptr,
            extra_cache,
            extra_indices,
            extra_indptr,
            part_m,
            part_l,
            part_acc,
            q.stride(0),
            q.stride(1),
            main_cache.stride(0),
            extra_cache.stride(0),
            part_m.stride(0),
            part_m.stride(1),
            part_acc.stride(0),
            part_acc.stride(1),
            part_acc.stride(2),
            main_cache.shape[0] * main_cache.shape[1],
            extra_cache.shape[0] * extra_cache.shape[1],
            main_cache.shape[1],
            extra_cache.shape[1],
            scale,
            num_heads,
            HAS_EXTRA=has_extra,
            NOPE_DIM=nope_head_dim,
            NOPE_BLOCK=nope_block,
            ROPE_DIM=rope_head_dim,
            # main_cache = swa_k_cache (C++ encoder, FNUZ on gfx942 / OCP on gfx950).
            # extra_cache = compressed kv_cache (Triton encoder, OCP everywhere).
            # Reading both with a single IS_FNUZ would decode one of them with the
            # wrong FNUZ/OCP scale ratio (~1.87×).
            IS_FNUZ_MAIN=is_fnuz,
            IS_FNUZ_EXTRA=False,
            BLOCK_H=block_h,
            BLOCK_K=block_k,
            NUM_SPLITS=num_splits,
            NUM_STAGES=1,
            num_warps=4,
        )

    fuse_inv_rope = inv_rope_positions is not None
    if fuse_inv_rope:
        assert inv_rope_cos_sin_cache is not None
        assert inv_rope_cos_sin_cache.shape[-1] == rope_head_dim, (
            "fused inverse RoPE expects cos_sin_cache laid out as "
            f"[P, {rope_head_dim}] = cos | sin, got "
            f"{tuple(inv_rope_cos_sin_cache.shape)}"
        )
        assert nope_head_dim % 2 == 0 and rope_head_dim % 2 == 0, (
            "fused inverse RoPE pairs adjacent lanes, so both head dims must "
            f"be even, got nope={nope_head_dim} rope={rope_head_dim}"
        )

    _sparse_attn_decode_reduce_kernel[(num_queries, num_heads)](
        part_m,
        part_l,
        part_acc,
        attn_sink,
        out,
        inv_rope_positions,
        inv_rope_cos_sin_cache,
        out_scale,
        out.stride(0),
        out.stride(1),
        out_scale.stride(0) if out_scale is not None else 0,
        head_dim // 32,
        part_m.stride(0),
        part_m.stride(1),
        part_acc.stride(0),
        part_acc.stride(1),
        part_acc.stride(2),
        inv_rope_cos_sin_cache.stride(0) if inv_rope_cos_sin_cache is not None else 0,
        num_heads,
        HAS_ATTN_SINK=has_attn_sink,
        ADAPTIVE_SPLITS=adaptive_splits,
        COMB_DIM=comb_dim,
        COMB_BLOCK=triton.next_power_of_2(comb_dim),
        BLOCK_H=1,
        NUM_SPLITS=num_splits,
        SPLITS_PAD=triton.next_power_of_2(num_splits),
        FUSE_INV_ROPE=fuse_inv_rope,
        NOPE=nope_head_dim,
        HALF=rope_head_dim // 2,
        QUANT_OUT=out_scale is not None,
        num_warps=4,
    )
    return out


def _rocm_sparse_attn_decode_triton(
    q: torch.Tensor,
    main_cache: torch.Tensor,
    main_indices: torch.Tensor,
    scale: float,
    attn_sink: torch.Tensor | None,
    nope_head_dim: int,
    rope_head_dim: int,
    extra_cache: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    main_lengths: torch.Tensor | None = None,
    extra_lengths: torch.Tensor | None = None,
    main_ragged_indices: torch.Tensor | None = None,
    main_ragged_indptr: torch.Tensor | None = None,
    extra_ragged_indices: torch.Tensor | None = None,
    extra_ragged_indptr: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    extra_cache_nan_free: bool = False,
    adaptive_splits: bool = False,
    inv_rope_positions: torch.Tensor | None = None,
    inv_rope_cos_sin_cache: torch.Tensor | None = None,
    out_mxfp8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    if main_ragged_indices is None or main_ragged_indptr is None:
        main_ragged_indices, main_ragged_indptr = build_ragged_indices_from_dense(
            main_indices,
            main_lengths
            if main_lengths is not None
            else (main_indices >= 0).sum(dim=-1, dtype=torch.int32),
            num_rows=main_cache.shape[0] * main_cache.shape[1],
        )

    if (
        (extra_ragged_indices is None or extra_ragged_indptr is None)
        and extra_cache is not None
        and extra_indices is not None
    ):
        extra_ragged_indices, extra_ragged_indptr = build_ragged_indices_from_dense(
            extra_indices,
            extra_lengths
            if extra_lengths is not None
            else (extra_indices >= 0).sum(dim=-1, dtype=torch.int32),
            num_rows=extra_cache.shape[0] * extra_cache.shape[1],
        )

    return _rocm_sparse_attn_decode_ragged_triton(
        q=q,
        main_cache=main_cache,
        main_indices=main_ragged_indices,
        main_indptr=main_ragged_indptr,
        scale=scale,
        attn_sink=attn_sink,
        nope_head_dim=nope_head_dim,
        rope_head_dim=rope_head_dim,
        extra_cache=extra_cache,
        extra_indices=extra_ragged_indices,
        extra_indptr=extra_ragged_indptr,
        out=out,
        extra_cache_nan_free=extra_cache_nan_free,
        adaptive_splits=adaptive_splits,
        inv_rope_positions=inv_rope_positions,
        inv_rope_cos_sin_cache=inv_rope_cos_sin_cache,
        out_mxfp8=out_mxfp8,
    )


def rocm_sparse_attn_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor | None,
    topk_length: torch.Tensor | None,
    scale: float,
    head_dim: int,
    nope_head_dim: int,
    rope_head_dim: int,
    attn_sink: torch.Tensor | None,
    output: torch.Tensor,
    ragged_indices: torch.Tensor | None = None,
    ragged_indptr: torch.Tensor | None = None,
    kv_cache_dtype: str = "auto",
) -> None:
    assert kv.ndim == 3 and kv.shape[1] == 1, (
        f"ROCm Triton sparse prefill expects kv=[skv,1,d], got {kv.shape}"
    )
    _validate_sparse_dims(
        head_dim,
        nope_head_dim,
        rope_head_dim,
        "rocm_sparse_attn_prefill",
    )
    opus_attn_sink = None if attn_sink is None else attn_sink[: q.shape[1]]
    if (
        _can_use_aiter_sparse_prefill_opus(q, kv.squeeze(1), opus_attn_sink, output)
        and _get_aiter_sparse_prefill_opus() is not None
    ):
        if ragged_indices is None or ragged_indptr is None:
            assert indices is not None
            indices_2d = indices.reshape(indices.shape[0], -1)
            ragged_indices, ragged_indptr = build_ragged_indices_from_dense(
                indices_2d,
                topk_length
                if topk_length is not None
                else (indices_2d >= 0).sum(dim=-1, dtype=torch.int32),
                num_rows=kv.shape[0],
            )
        assert opus_attn_sink is not None
        if _rocm_sparse_attn_prefill_ragged_aiter_opus(
            q=q,
            kv=kv.squeeze(1),
            indices=ragged_indices,
            indptr=ragged_indptr,
            scale=scale,
            attn_sink=opus_attn_sink,
            output=output,
        ):
            return

    if _can_use_aiter_pa_prefill_sparse(q, kv):
        from aiter.ops.triton.attention.pa_prefill_sparse import pa_prefill_sparse

        if ragged_indices is None or ragged_indptr is None:
            assert indices is not None
            indices_2d = indices.reshape(indices.shape[0], -1)
            ragged_indices, ragged_indptr = build_ragged_indices_from_dense(
                indices_2d,
                topk_length
                if topk_length is not None
                else (indices_2d >= 0).sum(dim=-1, dtype=torch.int32),
                num_rows=kv.shape[0],
            )
        _rocm_sparse_attn_prefill_aiter(
            pa_prefill_sparse,
            q=q,
            kv=kv.squeeze(1),
            indices=ragged_indices,
            indptr=ragged_indptr,
            scale=scale,
            attn_sink=opus_attn_sink,
            output=output,
        )
        return

    if ragged_indices is not None and ragged_indptr is not None:
        _rocm_sparse_attn_prefill_ragged_triton(
            q=q,
            kv=kv.squeeze(1),
            indices=ragged_indices,
            indptr=ragged_indptr,
            scale=scale,
            attn_sink=None if attn_sink is None else attn_sink[: q.shape[1]],
            nope_head_dim=nope_head_dim,
            rope_head_dim=rope_head_dim,
            out=output,
            is_mxfp4=kv_cache_dtype == "mxfp4_mla",
        )
    else:
        assert indices is not None
        indices_2d = indices.reshape(indices.shape[0], -1)
        _rocm_sparse_attn_prefill_triton(
            q=q,
            kv=kv.squeeze(1),
            indices=indices_2d,
            scale=scale,
            attn_sink=None if attn_sink is None else attn_sink[: q.shape[1]],
            nope_head_dim=nope_head_dim,
            rope_head_dim=rope_head_dim,
            topk_length=topk_length,
            out=output,
            is_mxfp4=kv_cache_dtype == "mxfp4_mla",
        )


def rocm_sparse_attn_decode_bf16(
    q: torch.Tensor,
    kv: torch.Tensor,
    scale: float,
    head_dim: int,
    nope_head_dim: int,
    rope_head_dim: int,
    attn_sink: torch.Tensor | None,
    output: torch.Tensor,
    ragged_indices: torch.Tensor,
    ragged_indptr: torch.Tensor,
    num_splits: int,
    kv_cache_dtype: str = "auto",
) -> None:
    """Run split-K sparse attention over decode rows using an unquantized KV cache.

    Args:
        q: Decode queries laid out as `[sq, h, d]`.
        kv: KV cache laid out as `[skv, 1, d]`.
        scale: Softmax scale.
        head_dim: Post-absorption head width.
        nope_head_dim: NoPE width of `head_dim`.
        rope_head_dim: RoPE width of `head_dim`.
        attn_sink: Optional per-head sink logits.
        output: Destination, written in place.
        ragged_indices: Flattened per-query KV slots.
        ragged_indptr: Segment offsets into `ragged_indices`, `[sq + 1]`.
        num_splits: KV splits per query, from
            `rocm_sparse_decode_bf16_num_splits`.
        kv_cache_dtype: `"mxfp4_mla"` reads `kv` as packed rows.

    """
    assert kv.ndim == 3 and kv.shape[1] == 1, (
        f"ROCm Triton sparse decode expects kv=[skv,1,d], got {kv.shape}"
    )
    _validate_sparse_dims(
        head_dim,
        nope_head_dim,
        rope_head_dim,
        "rocm_sparse_attn_decode_bf16",
    )
    num_queries, num_heads = q.shape[0], q.shape[1]
    direct = output.shape[-1] == head_dim
    out = (
        output
        if direct
        else torch.empty(
            (num_queries, num_heads, head_dim),
            dtype=output.dtype,
            device=output.device,
        )
    )
    _rocm_sparse_attn_decode_ragged_bf16_triton(
        q=q,
        kv=kv.squeeze(1),
        indices=ragged_indices,
        indptr=ragged_indptr,
        scale=scale,
        attn_sink=None if attn_sink is None else attn_sink[: q.shape[1]],
        nope_head_dim=nope_head_dim,
        rope_head_dim=rope_head_dim,
        num_splits=num_splits,
        out=out,
        is_mxfp4=kv_cache_dtype == "mxfp4_mla",
    )
    if not direct:
        output.copy_(out[..., : output.shape[-1]])


def rocm_sparse_attn_decode(
    q: torch.Tensor,
    kv_cache: torch.Tensor | None,
    swa_k_cache: torch.Tensor,
    swa_only: bool,
    topk_indices: torch.Tensor | None,
    topk_lens: torch.Tensor | None,
    swa_indices: torch.Tensor,
    swa_lens: torch.Tensor,
    swa_ragged_indices: torch.Tensor | None,
    swa_ragged_indptr: torch.Tensor | None,
    topk_ragged_indices: torch.Tensor | None,
    topk_ragged_indptr: torch.Tensor | None,
    attn_sink: torch.Tensor | None,
    scale: float,
    head_dim: int,
    nope_head_dim: int,
    rope_head_dim: int,
    output: torch.Tensor | None,
    extra_cache_nan_free: bool = False,
    adaptive_splits: bool = False,
    inv_rope_positions: torch.Tensor | None = None,
    inv_rope_cos_sin_cache: torch.Tensor | None = None,
    output_mxfp8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> int:
    """Run sparse MLA decode into `output`.

    Passing `inv_rope_positions` folds the inverse RoPE into the reduce
    epilogue. Returns how many leading rows of `output` came back rotated,
    so a caller mixing in a decode path that does not fuse still knows what it
    owes the standalone pass. Read it from the eager attention segment only.

    `output_mxfp8 = (data, scale)` replaces `output`: the reduce also
    MXFP8-quantizes the rotated rows for the FP8 wo_a (see
    `_rocm_sparse_attn_decode_ragged_triton`). It needs gfx950 and the fused
    inverse RoPE, and always covers every row.
    """
    assert swa_k_cache.dtype == torch.uint8, (
        "ROCm Triton sparse decode expects uint8 fp8_ds_mla SWA cache, "
        f"got {swa_k_cache.dtype}"
    )
    _validate_dsv4_sparse_dims(
        head_dim,
        nope_head_dim,
        rope_head_dim,
        "rocm_sparse_attn_decode",
    )

    main_indices = swa_indices.reshape(swa_indices.shape[0], -1)

    extra_cache = None
    extra_indices = None
    if not swa_only:
        assert kv_cache is not None
        assert topk_indices is not None or (
            topk_ragged_indices is not None and topk_ragged_indptr is not None
        )
        assert kv_cache.dtype == torch.uint8, (
            "ROCm Triton sparse decode expects uint8 fp8_ds_mla extra cache, "
            f"got {kv_cache.dtype}"
        )
        extra_cache = kv_cache
        if topk_indices is not None:
            extra_indices = topk_indices.reshape(topk_indices.shape[0], -1)

    if output_mxfp8 is not None:
        assert output is None, "output and output_mxfp8 are mutually exclusive"
        direct_out = None
    else:
        assert output is not None
        direct_out = output if _ON_GFX950 and output.dtype == torch.bfloat16 else None
    attn_out = _rocm_sparse_attn_decode_triton(
        q=q,
        main_cache=swa_k_cache,
        main_indices=main_indices,
        scale=scale,
        attn_sink=None if attn_sink is None else attn_sink[: q.shape[1]],
        nope_head_dim=nope_head_dim,
        rope_head_dim=rope_head_dim,
        extra_cache=extra_cache,
        extra_indices=extra_indices,
        main_lengths=swa_lens,
        extra_lengths=topk_lens,
        main_ragged_indices=swa_ragged_indices,
        main_ragged_indptr=swa_ragged_indptr,
        extra_ragged_indices=topk_ragged_indices,
        extra_ragged_indptr=topk_ragged_indptr,
        out=direct_out,
        extra_cache_nan_free=extra_cache_nan_free,
        adaptive_splits=adaptive_splits,
        inv_rope_positions=inv_rope_positions,
        inv_rope_cos_sin_cache=inv_rope_cos_sin_cache,
        out_mxfp8=output_mxfp8,
    )
    if output_mxfp8 is not None:
        return q.shape[0]
    assert output is not None
    if direct_out is None:
        output.copy_(attn_out.to(output.dtype))
    return output.shape[0] if inv_rope_positions is not None else 0


@triton.jit(do_not_specialize=["token_offset"])
def _prefill_topk_global_slots_kernel(
    out_ptr,
    lens_ptr,
    topk_ptr,
    topk_stride,
    token_to_req_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    is_valid_token_ptr,
    block_table_ptr,
    block_table_stride,
    token_offset,
    num_compressed,
    TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0)
    token = row + token_offset
    req = tl.load(token_to_req_ptr + token)
    query_start = tl.load(query_start_loc_ptr + req)
    query_len = tl.load(query_start_loc_ptr + req + 1) - query_start
    pos = tl.load(seq_lens_ptr + req) - query_len + token - query_start
    # Only (pos + 1) // ratio compressed tokens exist yet; the rest of the row
    # can hold stale indices.
    row_len = tl.minimum((pos + 1) // COMPRESS_RATIO, TOPK)
    row_len = tl.where(tl.load(is_valid_token_ptr + token), row_len, 0)

    for start in range(0, TOPK, BLOCK_W):
        cols = start + tl.arange(0, BLOCK_W)
        live = cols < row_len
        local = tl.load(topk_ptr + row * topk_stride + cols, mask=live, other=-1)
        valid = live & (local >= 0) & (local < num_compressed)
        local = tl.where(valid, local, 0)
        block = tl.load(
            block_table_ptr + req * block_table_stride + local // BLOCK_SIZE,
            mask=valid,
            other=0,
        )
        slot = tl.where(valid, block * BLOCK_SIZE + local % BLOCK_SIZE, -1)
        tl.store(out_ptr + row * TOPK + cols, slot, mask=cols < TOPK)
    tl.store(lens_ptr + row, row_len)


def build_prefill_topk_ragged_indices(
    topk_indices: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    is_valid_token: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    compress_ratio: int,
    num_compressed: int,
    token_offset: int,
    num_rows: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map prefill top-k rows to a ragged stream of compressed-cache slots.

    `topk_indices` holds local compressed positions for the prefill tokens,
    which sit at `token_offset` in the batch; `token_to_req_indices`,
    `query_start_loc`, `seq_lens` and `block_table` are batch-wide.
    `block_size` is the compressed cache's, i.e. already divided by the ratio.
    """
    topk_indices = topk_indices.reshape(topk_indices.shape[0], -1)
    num_tokens, width = topk_indices.shape
    dense = torch.empty(
        (num_tokens, width), dtype=torch.int32, device=topk_indices.device
    )
    lens = torch.empty(num_tokens, dtype=torch.int32, device=topk_indices.device)
    if num_tokens > 0 and width > 0:
        _prefill_topk_global_slots_kernel[(num_tokens,)](
            dense,
            lens,
            topk_indices,
            topk_indices.stride(0),
            token_to_req_indices,
            query_start_loc,
            seq_lens,
            is_valid_token,
            block_table,
            block_table.stride(0),
            token_offset,
            num_compressed,
            TOPK=width,
            COMPRESS_RATIO=compress_ratio,
            BLOCK_SIZE=block_size,
            BLOCK_W=min(triton.next_power_of_2(width), 1024),
        )
    else:
        lens.zero_()
    return build_ragged_indices_from_dense(dense, lens, num_rows=num_rows)

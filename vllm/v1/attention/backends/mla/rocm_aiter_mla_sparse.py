# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, cast

import numpy as np
import torch
import torch.distributed as dist

from vllm import _custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import (
    VllmConfig,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
)
from vllm.config.cache import CacheDType
from vllm.distributed.parallel_state import get_dcp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.mla_attention import (
    MLACommonMetadataBuilder,
)
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonImpl,
    SparseMLACommonMetadata,
    SparseMLACommonMetadataBuilder,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.triton_utils import tl, triton
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import async_tensor_h2d, np_to_pinned_tensor
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionLayer,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
from vllm.v1.attention.backends.mla.rocm_aiter_mla import (
    AiterMLAHelper,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    SparseMLAPrefillRoute,
    align_blocks_to_rows,
    flat_kv_row_view,
    gathered_prefill_shards,
    triton_filter_and_convert_dcp_index,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    triton_convert_req_index_to_global_index as convert_req_index_with_workspace,
)
from vllm.v1.attention.backends.utils import (
    get_dcp_local_seq_lens,
    split_prefill_chunks,
)
from vllm.v1.attention.ops.mxfp4_mla import row_bytes as mxfp4_row_bytes
from vllm.v1.attention.ops.mxfp4_mla.store import store_mxfp4_mla
from vllm.v1.attention.ops.octave_mla import row_bytes as octave3_row_bytes
from vllm.v1.attention.ops.octave_mla.store import store_octave3_mla
from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
    _rocm_sparse_attn_prefill_ragged_triton,
    build_ragged_indices_from_dense,
    rocm_sparse_attn_decode_bf16,
    rocm_sparse_attn_prefill,
    rocm_sparse_decode_bf16_num_splits,
)
from vllm.v1.attention.ops.shardq import gather_full_sinks_
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout
from vllm.v1.worker.workspace import current_workspace_manager

if TYPE_CHECKING:
    from vllm.model_executor.models.deepseek_v2 import Indexer
logger = init_logger(__name__)

# Max heads per program on the bf16 / fp8_ds_mla path of AITER's Triton
# sparse_mla_fwd (aiter sparse_mla.py).
AITER_SPARSE_MLA_HEAD_TILE = 16


@triton.jit
def _pack_valid_rows(
    source,
    stride,
    indptr,
    dest,
    Counts,
    rows,
    K: tl.constexpr,
    B: tl.constexpr,
    ROWS: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    value = tl.load(source + row * stride + col, col < K, other=-1)
    if ROWS == 0:
        keep = value >= 0
        start = tl.load(indptr + row)
        slot = tl.cumsum(keep.to(tl.int32), 0) - 1
    else:
        # Counts is given, so build indptr here instead of with a prefix sum.
        # Valid entries are then a prefix of the row, so the slot is col.
        r = tl.arange(0, ROWS)
        counts = tl.load(Counts + r, r < rows, other=0)
        start = tl.sum(tl.where(r < row, counts, 0))
        count = tl.sum(tl.where(r == row, counts, 0))
        keep = col < count
        slot = col
        tl.store(indptr + row + 1, start + count)
        if row == 0:
            tl.store(indptr, 0)
    tl.store(dest + start + slot, value, keep)


def _compact_dcp_indices(
    indices: torch.Tensor, counts: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Preserve each row's valid slot order while removing invalid KV entries.

    Args:
        indices: Per-row KV rows, where `-1` marks an invalid entry.
        counts: Optional per-row count of valid entries, which must then be a
            prefix of the row. Pass it to save the separate prefix sum.

    Returns:
        The CSR row pointer and the packed rows.

    """
    rows, topk = indices.shape
    if counts is None:
        indptr = torch.zeros(rows + 1, dtype=torch.int32, device=indices.device)
        valid = (indices >= 0).sum(dim=1, dtype=torch.int32)
        torch.cumsum(valid, dim=0, out=indptr[1:])
    else:
        # _pack_valid_rows fills indptr, but it does not run without rows.
        alloc = torch.empty if rows else torch.zeros
        indptr = alloc(rows + 1, dtype=torch.int32, device=indices.device)
    packed = torch.empty(indices.numel(), dtype=indices.dtype, device=indices.device)
    if rows:
        _pack_valid_rows[(rows,)](
            indices,
            indices.stride(0),
            indptr,
            packed,
            counts,
            rows,
            topk,
            triton.next_power_of_2(topk),
            0 if counts is None else max(16, triton.next_power_of_2(rows)),
        )
    return indptr, packed


@triton.jit
def _score_key(x):
    # Order-preserving int32 of an FP32 score; NaN sorts below -inf.
    bits = x.to(tl.int32, bitcast=True)
    key = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    return tl.where((bits & 0x7FFFFFFF) > 0x7F800000, -2147483648, key)


@triton.jit
def _select_owned_slots(
    Scores,
    Top,
    Local,
    Pages,
    Staging,
    Counts,
    rank,
    SS: tl.constexpr,
    TS: tl.constexpr,
    LS: tl.constexpr,
    PS: tl.constexpr,
    K: tl.constexpr,
    Page: tl.constexpr,
    Stride: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, K)
    # The k-th best score; candidates tied with it fill the remaining room in
    # rank-major position order.
    top = _score_key(tl.load(Top + row * TS + col))
    threshold = tl.min(top)
    room = K - tl.sum((top > threshold).to(tl.int32))
    score = _score_key(tl.load(Scores + row * SS + rank * K + col))
    local = tl.load(Local + row * LS + col)
    live = local >= 0
    tied = (live & (score == threshold)).to(tl.int32)
    if tl.sum(tied) > 0:
        for plane in range(0, rank):
            other = _score_key(tl.load(Scores + row * SS + plane * K + col))
            room -= tl.sum((other == threshold).to(tl.int32))
    keep = (live & (score > threshold)) | (
        (tl.cumsum(tied, 0) - tied < room) & (tied != 0)
    )
    keep_i = keep.to(tl.int32)
    dst = tl.cumsum(keep_i, 0) - keep_i
    local = tl.where(keep, local, 0)
    page = tl.load(Pages + row * PS + local // Page, keep, other=0)
    tl.store(Staging + row * K + dst, page * Stride + local % Page, keep)
    tl.store(Counts + row, tl.sum(keep_i))


_score_widths: dict[tuple[torch.device, int], torch.Tensor] = {}


def merge_dcp_scores(
    scores: torch.Tensor,
    local_indices: torch.Tensor,
    token_block_table: torch.Tensor,
    rank: int,
    world_size: int,
    page_size: int,
    block_stride_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge rank-major score candidates into this rank's physical CSR slots.

    Same selection as aiter `flydsl_dcp_topk_merge`: the global top-k by
    score, ties at the k-th score taken in rank-major position order.
    """
    rows, k = local_indices.shape
    width = scores.shape[1]
    assert width == world_size * k and scores.stride(1) == 1
    ends = _score_widths.get((scores.device, width))
    if ends is None or ends.numel() < rows:
        ends = torch.full(
            (max(rows, 1024),), width, dtype=torch.int32, device=scores.device
        )
        _score_widths[(scores.device, width)] = ends
    # Only the k-th score is used: any tie order is fine here.
    top = torch.empty(local_indices.shape, dtype=torch.float32, device=scores.device)
    rocm_aiter_ops.indexer_top_k_decode(
        scores,
        1,
        ends,
        torch.empty_like(local_indices),
        k,
        values=top,
    )
    staging = torch.empty_like(local_indices)
    counts = torch.empty(rows, dtype=torch.int32, device=scores.device)
    _select_owned_slots[(rows,)](
        scores,
        top,
        local_indices,
        token_block_table,
        staging,
        counts,
        rank,
        scores.stride(0),
        top.stride(0),
        local_indices.stride(0),
        token_block_table.stride(0),
        k,
        page_size,
        block_stride_rows,
        num_warps=8,
    )
    indptr, slots = _compact_dcp_indices(staging, counts)
    return slots, indptr


def _use_rocm_sparse_triton(
    *,
    kv_cache_dtype: str,
    head_size: int,
    kv_lora_rank: int,
    num_prefills: int,
    num_decodes: int,
    num_decode_tokens: int,
    max_query_len: int,
) -> bool:
    """Select the rope-free BF16 path not supported by AITER sparse MLA.

    The ragged Triton kernel indexes metadata per query token, so multi-token
    speculative verification rows have the same capability requirements as
    plain decode rows.
    """
    from vllm.platforms.rocm import on_gfx1250

    return (
        not kv_cache_dtype.startswith("fp8")
        # Packed latent rows (with or without rope dims) only have Triton reads.
        and (
            head_size == kv_lora_rank
            or on_gfx1250()
            or kv_cache_dtype in _PACKED_LATENT_DTYPES
        )
        and (num_prefills > 0 or num_decodes > 0)
    )


def _use_triton_long_bf16_prefill(
    kv_dtype: torch.dtype,
    metadata: "ROCMAiterMLASparseMetadata",
) -> bool:
    """Only gfx942 routes long pure BF16 prefills to Triton.

    Other archs must keep persistent AITER metadata for these batches.
    """
    from vllm.platforms.rocm import on_gfx942

    return (
        on_gfx942()
        and kv_dtype == torch.bfloat16
        and metadata.num_decodes == 0
        and metadata.num_prefills > 0
        and metadata.prefill_max_seq_len > metadata.topk_tokens
    )


def _aiter_uses_persistent_mla_decode(
    num_tokens: int, num_heads: int, q_dtype: torch.dtype, kv_dtype: torch.dtype
) -> bool:
    """AITER ignores persistent metadata for some gfx950 BF16 16-head batches."""
    try:
        from aiter.mla import _use_persistent_mla_decode
    except ImportError:
        return True
    return _use_persistent_mla_decode(num_tokens, num_heads, 1, q_dtype, kv_dtype)


@triton.jit
def _fit_kpool_indices_kernel(
    token_indices_ptr,  # int32 [num_tokens, NUM_TOPK_TOKENS + TAIL_WIDTH]
    out_ptr,  # int32 [num_tokens, NUM_TOPK_TOKENS]
    ti_stride0,
    ti_stride1,
    out_stride0,
    out_stride1,
    NUM_TOPK_TOKENS: tl.constexpr,
    TAIL_WIDTH: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_TAIL: tl.constexpr,
):
    row_ptr = token_indices_ptr + tl.program_id(0) * ti_stride0
    columns = tl.arange(0, BLOCK_T)
    column_mask = columns < NUM_TOPK_TOKENS
    history = tl.load(row_ptr + columns * ti_stride1, mask=column_mask, other=-1)

    tail_columns = tl.arange(0, BLOCK_TAIL)
    tail = tl.load(
        row_ptr + (NUM_TOPK_TOKENS + tail_columns) * ti_stride1,
        mask=tail_columns < TAIL_WIDTH,
        other=-1,
    )

    valid_history = tl.sum((history >= 0).to(tl.int32))
    valid_tail = tl.sum((tail >= 0).to(tl.int32))
    keep_history = tl.minimum(valid_history, NUM_TOPK_TOKENS - valid_tail)

    tail_offsets = columns - keep_history
    tail_values = tl.load(
        row_ptr + (NUM_TOPK_TOKENS + tail_offsets) * ti_stride1,
        mask=column_mask & (tail_offsets >= 0) & (tail_offsets < TAIL_WIDTH),
        other=-1,
    )
    fitted = tl.where(columns < keep_history, history, tail_values)
    fitted = tl.where(columns < keep_history + valid_tail, fitted, -1)
    tl.store(
        out_ptr + tl.program_id(0) * out_stride0 + columns * out_stride1,
        fitted,
        mask=column_mask,
    )


def fit_kpool_indices_to_aiter(
    token_indices: torch.Tensor, topk_tokens: int
) -> torch.Tensor:
    """Keep the live kpool tail while fitting AITER's fixed top-k width."""
    if token_indices.shape[1] < topk_tokens:
        raise ValueError("token_indices width must be at least topk_tokens")
    if token_indices.shape[1] == topk_tokens:
        return token_indices

    num_tokens, width = token_indices.shape
    tail_width = width - topk_tokens
    output = torch.empty(
        (num_tokens, topk_tokens),
        dtype=token_indices.dtype,
        device=token_indices.device,
    )
    if num_tokens == 0:
        return output

    _fit_kpool_indices_kernel[(num_tokens,)](
        token_indices,
        output,
        token_indices.stride(0),
        token_indices.stride(1),
        output.stride(0),
        output.stride(1),
        NUM_TOPK_TOKENS=topk_tokens,
        TAIL_WIDTH=tail_width,
        BLOCK_T=triton.next_power_of_2(topk_tokens),
        BLOCK_TAIL=triton.next_power_of_2(tail_width),
    )
    return output


@triton.jit
def _convert_req_index_to_global_index_kernel(
    req_id_ptr,  # int32 [num_tokens]
    block_table_ptr,  # int32 [num_requests, max_num_blocks_per_req]
    token_indices_ptr,  # int32 [num_tokens, NUM_TOPK_TOKENS]
    cu_seqlens_ptr,  # int32 [num_tokens + 1]
    out_ptr,  # int32 [num_tokens, NUM_TOPK_TOKENS]
    # shapes (compile-time where possible)
    max_num_blocks_per_req: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_STRIDE_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,  # tile width along columns
    # strides (in elements)
    bt_stride0,
    bt_stride1,
    ti_stride0,
    ti_stride1,
):
    # program_id(0) -> token_id (row)
    # program_id(1) -> tile index along columns
    token_id = tl.program_id(0)
    tile_id = tl.program_id(1)

    # Each program covers BLOCK_N consecutive columns
    indice_id = tile_id * BLOCK_N + tl.arange(0, BLOCK_N)

    # Load request id for this token (no mask: grid is exact)
    req = tl.load(req_id_ptr + token_id)

    # Load cumulative sequence lengths to get starting index of this request
    seq_start = tl.load(cu_seqlens_ptr + token_id)
    seq_end = tl.load(cu_seqlens_ptr + token_id + 1)

    if tile_id * BLOCK_N + seq_start >= seq_end:
        return

    # Load token indices for this tile
    ti_ptr = token_indices_ptr + token_id * ti_stride0 + indice_id * ti_stride1
    tok = tl.load(ti_ptr)  # int32

    # Only token == -1 should propagate as -1
    is_invalid_tok = tok < 0

    # Compute block id and in-block offset
    block_id = tok // BLOCK_SIZE
    inblock_off = tok % BLOCK_SIZE

    # Guard block_table access
    valid_block = (block_id < max_num_blocks_per_req) & (block_id >= 0)
    bt_ptr = block_table_ptr + req * bt_stride0 + block_id * bt_stride1
    base = tl.load(bt_ptr, mask=valid_block, other=0)

    out_val = tl.where(
        is_invalid_tok | (~valid_block), 0, base * BLOCK_STRIDE_ROWS + inblock_off
    )
    out_ptr_ij = out_ptr + seq_start + indice_id
    out_ptr_ij_mask = (seq_start + indice_id) < seq_end

    # store the results with mask
    tl.store(out_ptr_ij, out_val, mask=out_ptr_ij_mask)


def triton_convert_req_index_to_global_index(
    req_id: torch.Tensor,  # int32 [num_tokens]
    block_table: torch.Tensor,  # int32 [num_requests, max_num_blocks_per_req]
    token_indices: torch.Tensor,  # int32 [num_tokens, NUM_TOPK_TOKENS]
    cu_seqlens: torch.Tensor,  # int32 [num_tokens + 1]
    paged_kv_indices: torch.Tensor,  # int32 [num_tokens * topk] out_buffer
    BLOCK_STRIDE_ROWS: int,
    BLOCK_SIZE: int = 64,
    NUM_TOPK_TOKENS: int = 2048,
    BLOCK_N: int = 128,  # tile width along columns
):
    """out[token_id, indice_id] =
        block_table[req_id[token_id],
            token_indices[token_id, indice_id] // BLOCK_SIZE] * BLOCK_STRIDE_ROWS
        + token_indices[token_id, indice_id] % BLOCK_SIZE

    Only when token_indices[token_id, indice_id] == -1 do we output -1.
    For safety, we also output -1 if the derived block_id would be
        out-of-bounds.
    """
    assert req_id.dtype == torch.int32
    assert block_table.dtype == torch.int32
    assert token_indices.dtype == torch.int32
    assert req_id.shape[0] == token_indices.shape[0], (
        f"req_id ({req_id.shape[0]}) and token_indices ({token_indices.shape[0]}) "
        "must cover the same tokens"
    )
    assert token_indices.shape[1] == NUM_TOPK_TOKENS
    assert NUM_TOPK_TOKENS % BLOCK_N == 0, (
        f"NUM_TOPK_TOKENS ({NUM_TOPK_TOKENS}) must be divisible byBLOCK_N ({BLOCK_N})"
    )
    # print("req_id: ", req_id, flush=True)
    num_tokens = req_id.shape[0]
    _, max_num_blocks_per_req = block_table.shape
    tiles_per_row = NUM_TOPK_TOKENS // BLOCK_N

    # Ensure contiguous tensors on the same device
    req_id_c = req_id.contiguous()
    block_table_c = block_table.contiguous()
    token_indices_c = token_indices.contiguous()

    # Strides in elements
    bt_stride0, bt_stride1 = block_table_c.stride()
    ti_stride0, ti_stride1 = token_indices_c.stride()

    # Exact 2D grid: tokens × column tiles
    grid = (num_tokens, tiles_per_row)

    _convert_req_index_to_global_index_kernel[grid](
        req_id_c,
        block_table_c,
        token_indices_c,
        cu_seqlens,
        paged_kv_indices,
        # shapes / constexprs
        max_num_blocks_per_req,
        BLOCK_SIZE,
        BLOCK_STRIDE_ROWS,
        BLOCK_N,
        # strides
        bt_stride0,
        bt_stride1,
        ti_stride0,
        ti_stride1,
    )
    return


@triton.jit
def generate_sparse_seqlen_kernel(
    seq_len_ptr,  # [num_seq]
    cu_query_lens_ptr,  # [num_seq]
    out_ptr,  # [num_query_tokens]
    topk_token: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    seq_id = tl.program_id(0)
    query_offset = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    query_start = tl.load(cu_query_lens_ptr + seq_id)
    query_end = tl.load(cu_query_lens_ptr + seq_id + 1)
    if query_start + tl.program_id(1) * BLOCK_SIZE > query_end:
        return
    query_len = query_end - query_start
    query_mask = query_offset + query_start < query_end
    seq_len = tl.load(seq_len_ptr + seq_id)
    # Just return since the out_ptr is zero initialized.
    if seq_len == 0:
        return
    context_start_point = seq_len - query_len
    sparse_seqlen = context_start_point + query_offset
    sparse_seqlen_masked = tl.where(
        sparse_seqlen + 1 < topk_token, sparse_seqlen + 1, topk_token
    )
    tl.store(
        out_ptr + query_start + query_offset, sparse_seqlen_masked, mask=query_mask
    )


def generate_sparse_seqlen_triton(
    seq_lens: torch.Tensor,
    cu_query_lens: torch.Tensor,
    topk_token: int,
    num_tokens: int,
    max_query_len: int,
):
    num_seqs = cu_query_lens.size(0) - 1
    # zero initialize the tensor to make sure invalid positions will be zero
    out = torch.zeros([num_tokens], dtype=torch.int32, device=cu_query_lens.device)
    block_size = 64
    num_block_per_row = triton.cdiv(max_query_len, block_size)
    grid = (
        num_seqs,
        num_block_per_row,
    )
    generate_sparse_seqlen_kernel[grid](
        seq_lens,
        cu_query_lens,
        out,
        topk_token,
        block_size,
    )
    return out


_PCP_DCP_BF16_KV_REASON = (
    "PCP with DCP requires an fp8 KV cache; BF16 gives wrong outputs"
)
# fp8_ds_mla DCP runs the packed-row K3.1 path, which has no PCP+DCP KV gather.
_PCP_DCP_FP8_DS_MLA_REASON = "PCP with DCP not supported with kv_cache_dtype=fp8_ds_mla"


_COMPACT_SCAN_MAX_TOKENS = 2048


@triton.jit
def _compact_topk_to_ragged_kernel(
    topk_ptr,  # int32 [num_tokens, topk_stride], valid entries first
    counts_ptr,  # int32 [num_tokens]
    indptr_ptr,  # int32 [num_tokens + 1]
    out_ptr,  # int32 [>= indptr[num_tokens]]
    topk_stride,
    num_tokens,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    SCAN_BLOCK: tl.constexpr,
    SCAN: tl.constexpr,
):
    token_id = tl.program_id(0)
    count = tl.load(counts_ptr + token_id)
    if SCAN:
        # Each row sums the counts before it, saving the prefix-sum launches.
        row_start = 0
        for scan_start in range(0, token_id, SCAN_BLOCK):
            scan = scan_start + tl.arange(0, SCAN_BLOCK)
            row_start += tl.sum(
                tl.load(counts_ptr + scan, mask=scan < token_id, other=0)
            )
        tl.store(indptr_ptr + token_id, row_start)
        if token_id == num_tokens - 1:
            tl.store(indptr_ptr + num_tokens, row_start + count)
    else:
        row_start = tl.load(indptr_ptr + token_id)
    offsets = tl.arange(0, BLOCK)
    indices = tl.load(
        topk_ptr + token_id * topk_stride + offsets,
        mask=offsets < tl.minimum(count, WIDTH),
    )
    tl.store(out_ptr + row_start + offsets, indices, mask=offsets < count)


def compact_topk_to_ragged(
    topk_indices: torch.Tensor,
    valid_counts: torch.Tensor,
    indptr: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Pack each row's first valid_counts entries into a ragged index stream."""
    num_tokens, width = topk_indices.shape
    # The in-kernel scan is quadratic in num_tokens; past a few thousand rows
    # a separate cumsum is cheaper.
    scan = num_tokens <= _COMPACT_SCAN_MAX_TOKENS
    if not scan:
        indptr[:1].zero_()
        torch.cumsum(valid_counts, dim=0, out=indptr[1 : num_tokens + 1])
    _compact_topk_to_ragged_kernel[(num_tokens,)](
        topk_indices,
        valid_counts,
        indptr,
        out,
        topk_indices.stride(0),
        num_tokens,
        WIDTH=width,
        BLOCK=triton.next_power_of_2(width),
        SCAN_BLOCK=1024,
        SCAN=scan,
    )


# Slot -> expanded-row map shared by the layers of a stream (they run one at a
# time; micro-batches on other streams get their own); one extra entry absorbs
# out-of-range slots.
_OCTAVE3_SLOT_MAPS: dict[tuple[torch.device, int, int], torch.Tensor] = {}
# Expand a prefill step's requests to BF16 once from one prefill token per this
# many context tokens: each query reads topk rows for every head.
_OCTAVE3_EXPAND_ROWS_PER_TOKEN = 256
# Cap on the BF16 expansion (rows of 1152 bytes at 576 dims): above it the
# prefill tokens read the packed rows in place instead.
_OCTAVE3_EXPAND_MAX_ROWS = 1 << 20


def _octave3_prefill_len(md: "ROCMAiterMLASparseMetadata") -> int:
    """Longest prefill sequence of the step (the batch's longest when the
    metadata did not compute it)."""
    return md.prefill_max_seq_len or md.max_seq_len


def _octave3_expand_pays(prefill_tokens: int, rows: int) -> bool:
    return (
        prefill_tokens * _OCTAVE3_EXPAND_ROWS_PER_TOKEN >= rows
        and rows <= _OCTAVE3_EXPAND_MAX_ROWS
    )


def _octave3_prefill_rows(
    kv: torch.Tensor,
    md: "ROCMAiterMLASparseMetadata",
    head_size: int,
    block_stride_rows: int,
    num_positions: int | None = None,
    indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 rows of the step's prefill requests and the ragged indices remapped
    to them: ([rows, 1, head_size], indices). Only the prefill tokens' entries of
    the returned indices are meaningful."""
    from vllm.v1.attention.ops.octave_mla.read import expand_octave3_rows

    num_slots = kv.shape[0]
    bs = md.block_size
    # Every position below the step's longest sequence, per prefill request:
    # flat row block * block_stride_rows + offset (flat_kv_row_view).
    # Under DCP the block table holds rank-local positions. At least 16 rows:
    # Triton specializes a row count of 1 to a constant, which AITER's gluon
    # sparse MLA cannot take.
    pos = torch.arange(
        max(_octave3_prefill_len(md) if num_positions is None else num_positions, 16),
        device=kv.device,
    )
    table = md.block_table[md.num_decodes : md.num_decodes + md.num_prefills]
    page = (pos // bs).clamp(max=table.shape[1] - 1)
    slots = (table.long()[:, page] * block_stride_rows + pos % bs).reshape(-1)
    rows = expand_octave3_rows(kv.view(num_slots, -1), slots, head_size)
    key = (kv.device, num_slots, torch.cuda.current_stream(kv.device).cuda_stream)
    slot_map = _OCTAVE3_SLOT_MAPS.get(key)
    if slot_map is None:
        slot_map = _OCTAVE3_SLOT_MAPS[key] = torch.empty(
            num_slots + 1, dtype=torch.int32, device=kv.device
        )
    # A slot listed twice gets either row: both hold its latent.
    in_range = (slots >= 0) & (slots < num_slots)
    slot_map[torch.where(in_range, slots, num_slots)] = torch.arange(
        slots.shape[0], dtype=torch.int32, device=kv.device
    )
    idx = md.paged_kv_indices if indices is None else indices
    assert idx is not None
    remapped = torch.where(idx >= 0, slot_map[idx.clamp(0, num_slots - 1)], -1)
    return rows.view(-1, 1, head_size), remapped


def _dcp_local_positions(seq_len: int, dcp: int, interleave: int) -> int:
    """Rank-local positions covering `seq_len` tokens dealt to `dcp` ranks in
    groups of `interleave`."""
    return -(-seq_len // (dcp * interleave)) * interleave


# Packed-row KV dtypes whose DCP attends the merged top-k through forward_mqa's
# packed-row branch instead of _forward_dcp.
_PACKED_ROW_DCP_DTYPES = ("fp8_ds_mla", "octave3_mla")

_PACKED_LATENT_DTYPES = {
    "mxfp4_mla": (mxfp4_row_bytes, store_mxfp4_mla),
    "octave3_mla": (octave3_row_bytes, store_octave3_mla),
}


class ROCMAiterMLASparseBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "mxfp4_mla",
        "octave3_mla",
        "fp8_ds_mla",
    ]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [1, MultipleOf(16)]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        return align_blocks_to_rows(spec)

    @staticmethod
    def get_name() -> str:
        return "ROCM_AITER_MLA_SPARSE"

    @staticmethod
    def get_builder_cls() -> type["ROCMAiterMLASparseMetadataBuilder"]:
        return ROCMAiterMLASparseMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type["ROCMAiterMLASparseImpl"]:
        return ROCMAiterMLASparseImpl

    @classmethod
    def is_mla(cls) -> bool:
        return True

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.LBNHC, KVCacheLayout.LBHNC, KVCacheLayout.BLHNC)

    @classmethod
    def supports_sink(cls) -> bool:
        from vllm.platforms.rocm import on_mi3xx

        return on_mi3xx()

    @classmethod
    def validate_configuration(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: CacheDType | None,
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        use_per_head_quant_scales: bool,
        device_capability: "DeviceCapability",
        attn_type: str,
        has_sliding_window: bool = False,
        use_non_causal: bool = False,
        use_batch_invariant: bool = False,
        use_kv_connector: bool = False,
        use_pcp: bool = False,
        use_adaptive_verification: bool = False,
        use_dcp: bool = False,
        use_rswa: bool = False,
        use_hisparse: bool = False,
    ) -> list[str]:
        invalid_reasons = super().validate_configuration(
            head_size=head_size,
            dtype=dtype,
            kv_cache_dtype=kv_cache_dtype,
            block_size=block_size,
            use_mla=use_mla,
            has_sink=has_sink,
            use_sparse=use_sparse,
            use_mm_prefix=use_mm_prefix,
            use_per_head_quant_scales=use_per_head_quant_scales,
            device_capability=device_capability,
            attn_type=attn_type,
            has_sliding_window=has_sliding_window,
            use_non_causal=use_non_causal,
            use_batch_invariant=use_batch_invariant,
            use_kv_connector=use_kv_connector,
            use_pcp=use_pcp,
            use_adaptive_verification=use_adaptive_verification,
            use_dcp=use_dcp,
            use_rswa=use_rswa,
            use_hisparse=use_hisparse,
        )
        # The DCP merge needs an LSE, which the sink and RoPE-free BF16
        # (Triton) paths do not return.
        fp8_kv = (kv_cache_dtype or "").startswith("fp8")
        if use_dcp and (has_sink or (head_size == 512 and not fp8_kv)):
            invalid_reasons.append(
                "DCP not supported with attention sinks or a RoPE-free BF16 KV cache"
            )
        if use_pcp and use_dcp and not fp8_kv:
            invalid_reasons.append(_PCP_DCP_BF16_KV_REASON)
        if use_pcp and use_dcp and kv_cache_dtype == "fp8_ds_mla":
            invalid_reasons.append(_PCP_DCP_FP8_DS_MLA_REASON)
        return invalid_reasons

    @classmethod
    def supports_hisparse(cls) -> bool:
        return True

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: CacheDType | None,
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        device_capability: DeviceCapability,
    ) -> str | None:
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None or vllm_config.attention_config.hisparse_config is None:
            return None
        return cls.hisparse_unsupported_reason(
            head_size, dtype, kv_cache_dtype, has_sink
        )

    @staticmethod
    def fp8_row_layout_unsupported_reason(
        head_size: int,
        kv_cache_dtype: str | None,
        triton_sparse_mla: bool,
    ) -> str | None:
        """AITER decodes the 512 + 64 MLA row layout only.

        Its decode kernels take no head size, so a narrower row would be read
        past its end rather than rejected; AITER asserts 576 instead. A
        rope-free model has no rope half, so fp8 cannot reach that kernel. The
        Triton fallback needs VLLM_ROCM_USE_AITER and
        VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA (the latter is inert without the
        former, and the lane is gfx950 only), so only offer it where it exists.
        DCP decode already runs aiter's Triton kernel, so it is exempt.
        """
        from vllm.platforms.rocm import get_cdna_version

        if kv_cache_dtype not in ("fp8", "fp8_e4m3"):
            return None
        if head_size == 576 or triton_sparse_mla:
            return None
        if get_cdna_version() == 4:
            remedy = (
                " Set VLLM_ROCM_USE_AITER=1 and "
                "VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=1 to use the Triton "
                "kernel, or use a bfloat16 KV cache."
            )
        else:
            remedy = " Use a bfloat16 KV cache."
        return (
            "AITER sparse MLA decodes the 512 + 64 MLA row layout only, and a "
            f"{head_size}-element row cannot use an {kv_cache_dtype} KV "
            f"cache.{remedy}"
        )

    @staticmethod
    def hisparse_unsupported_reason(
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: str | None,
        has_sink: bool,
    ) -> str | None:
        from vllm.platforms.rocm import on_gfx950

        # The hot-buffer path runs aiter's Triton sparse MLA kernel, which has
        # 64-bit offsets and no persistent metadata.
        if not on_gfx950():
            return "HiSparse requires gfx950"
        if kv_cache_dtype not in (None, "auto", "bfloat16", "fp8", "fp8_e4m3"):
            return f"HiSparse does not support kv-cache dtype {kv_cache_dtype!r}"
        if dtype != torch.bfloat16:
            return "HiSparse requires a bfloat16 model"
        if has_sink:
            return "HiSparse does not support attention sinks"
        if head_size != 576:
            return "HiSparse requires the 512 + 64 MLA head layout"
        return None


# Indexer writes per shared top-k buffer, in layer construction order.
_INDEX_EPOCHS: dict[int, int] = {}


def _index_epoch(buf: object, owns_indexer: bool) -> int:
    """Number of indexer writes up to and including this layer."""
    # id(): tensors are unhashable, and the buffer outlives every reader.
    epoch = _INDEX_EPOCHS.get(id(buf), 0) + (1 if owns_indexer else 0)
    _INDEX_EPOCHS[id(buf)] = epoch
    return epoch


def _pcp_dcp_shard_rows(vllm_config: VllmConfig) -> int:
    """Per-rank KV rows of a PCP+DCP prefill chunk; the all-gather of every
    rank's shard holds the chunk's whole context."""
    parallel_config = vllm_config.parallel_config
    dcp_world_size = parallel_config.decode_context_parallel_size
    interleave = parallel_config.cp_kv_cache_interleave_size
    rows = max(
        MLACommonMetadataBuilder.determine_chunked_prefill_workspace_size(vllm_config),
        vllm_config.model_config.max_model_len,
    )
    return cdiv(rows, dcp_world_size * interleave) * interleave


@dataclass
class ROCMAiterMLASparsePCPDCPPrefillChunk:
    """Prefill rows that attend over the DCP all-gather of their context."""

    tokens: slice
    # One entry per request: its block table row and the chunk-relative
    # offsets of its slice of this rank's KV shard.
    block_table: torch.Tensor
    cu_shard_rows: torch.Tensor
    # Entry of each token in ``tokens``.
    entry_ids: torch.Tensor
    shard_rows: int


@dataclass(kw_only=True)
class ROCMAiterMLASparseMetadata(SparseMLACommonMetadata):
    qo_indptr: torch.Tensor | None = None
    paged_kv_last_page_len: torch.Tensor | None = None
    paged_kv_indices: torch.Tensor | None = None
    paged_kv_indptr: torch.Tensor | None = None
    attn_out_dtype: torch.dtype | None = None

    # Per-token page ids, cached on first use by the DCP score-only path.
    _dcp_token_pages: torch.Tensor | None = None

    # Source buffer and index_epoch of paged_kv_indices; -1 before any remap.
    remapped_buf: object = None
    remapped_epoch: int = -1

    # Persistent MLA metadata (only populated when persistent mode is enabled,
    # i.e. when the aiter sparse decode kernel supports work-stealing splits).
    work_meta_data: torch.Tensor | None = None
    work_indptr: torch.Tensor | None = None
    work_info_set: torch.Tensor | None = None
    reduce_indptr: torch.Tensor | None = None
    reduce_final_map: torch.Tensor | None = None
    reduce_partial_map: torch.Tensor | None = None

    pcp_dcp_prefill_chunks: list[ROCMAiterMLASparsePCPDCPPrefillChunk] | None = None


@dataclass
class ROCMAiterMLASparseMetadataBuilder(
    SparseMLACommonMetadataBuilder[ROCMAiterMLASparseMetadata]
):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    metadata_cls = ROCMAiterMLASparseMetadata

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.model_dtype = vllm_config.model_config.dtype
        self.kv_cache_dtype = vllm_config.cache_config.cache_dtype
        parallel_config = vllm_config.parallel_config
        max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens

        self._init_reorder_batch_threshold(
            1, supports_spec_as_decode=True, supports_dcp_with_varlen=True
        )

        self.num_heads = self.model_config.get_num_attention_heads(parallel_config)
        attention_context = vllm_config.compilation_config.static_forward_context
        # Sink decode must use AITER's nonpersistent path. In particular,
        # gfx942 has no persistent+LSE kernel, and its metadata heuristic
        # terminates for HY-V4's TP1 H64 shape. The Triton sparse MLA kernel
        # never reads the persistent metadata either.
        # fp8_ds_mla never reads it either: its forward_mqa branch always
        # routes to aiter's Triton sparse_mla_fwd.
        # DCP attends each layer's local top-k slots, so the per-token KV
        # lengths differ by layer and need the nonpersistent LSE path.
        # HiSparse attends on the hot buffer through the Triton kernel too.
        self._use_persistent_metadata = (
            self.dcp_world_size == 1
            and vllm_config.attention_config.hisparse_config is None
            and all(
                getattr(attention_context[name].impl, "sinks", None) is None
                and not getattr(
                    attention_context[name].impl, "use_aiter_sparse_mla", False
                )
                and getattr(attention_context[name].impl, "kv_cache_dtype", None)
                != "fp8_ds_mla"
                for name in layer_names
            )
        )
        # Bounds the KV-split heuristic (see `_sparse_decode_max_split`).
        self._num_compute_units = current_platform.num_compute_units()
        # this is ignored by `flash_mla_with_kvcache` if indices not None
        self.dummy_block_table = torch.empty(
            (1, 1), dtype=torch.int32, device=self.device
        )

        self.req_id_per_token_buffer = torch.zeros(
            (vllm_config.scheduler_config.max_num_batched_tokens,),
            dtype=torch.int32,
            device=device,
        )
        self.qo_indptr = torch.arange(
            0, max_num_batched_tokens + 1, dtype=torch.int32, device=device
        )
        self.paged_kv_last_page_len = torch.ones(
            max_num_batched_tokens, dtype=torch.int32, device=device
        )

        # These two needs to be calculated in runtime,
        # but we still needs to prepare the buffer
        self.paged_kv_indices = torch.zeros(
            [max_num_batched_tokens * self.topk_tokens],
            dtype=torch.int32,
            device=device,
        )
        self.paged_kv_indptr = torch.zeros(
            [max_num_batched_tokens + 1], dtype=torch.int32, device=device
        )
        if self.use_shardq:
            self._shardq_kv_indptr = torch.zeros_like(self.paged_kv_indptr)

        # ----- Persistent MLA metadata buffers -----
        # The aiter sparse decode kernel supports a "persistent" path that
        # uses precomputed work-splitting metadata for better load balancing
        # across CUs. Mirrors the approach used in rocm_aiter_mla.py.
        #
        # In the sparse case each query token is its own "batch" entry in the
        # qo_indptr (qo_indptr = [0, 1, 2, ..., num_tokens]) and max_qo_len=1.
        # We pad get_mla_metadata_info_v1's batch_size to max_num_batched_tokens
        # so the buffers are large enough for any decode shape we might see.
        from aiter import dtypes, get_mla_metadata_info_v1

        # Keep metadata sizing consistent with the padded tensor shape passed
        # to the sparse decode kernel.
        self._num_attention_heads = AiterMLAHelper.get_actual_mla_num_heads(
            self.num_heads
        )

        q_dtype = self.model_dtype
        kv_cache_dtype_str = getattr(vllm_config.cache_config, "cache_dtype", "auto")
        if kv_cache_dtype_str in ("fp8", "fp8_e4m3", "fp8_e5m2"):
            kv_cache_dtype_str = "fp8"
            q_dtype = dtypes.fp8
        else:
            kv_cache_dtype_str = "bf16"
        kv_dtype = dtypes.d_dtypes.get(kv_cache_dtype_str, dtypes.bf16)
        self._mla_q_dtype = q_dtype
        self._mla_kv_dtype = kv_dtype

        (
            (work_meta_data_size, work_meta_data_type),
            (work_indptr_size, work_indptr_type),
            (work_info_set_size, work_info_set_type),
            (reduce_indptr_size, reduce_indptr_type),
            (reduce_final_map_size, reduce_final_map_type),
            (reduce_partial_map_size, reduce_partial_map_type),
        ) = get_mla_metadata_info_v1(
            max_num_batched_tokens,
            1,
            self._num_attention_heads,
            q_dtype,
            kv_dtype,
            is_sparse=True,
            fast_mode=True,
        )
        self._mla_work_meta_data = torch.empty(
            work_meta_data_size, dtype=work_meta_data_type, device=device
        )
        self._mla_work_indptr = torch.empty(
            work_indptr_size, dtype=work_indptr_type, device=device
        )
        self._mla_work_info_set = torch.empty(
            work_info_set_size, dtype=work_info_set_type, device=device
        )
        self._mla_reduce_indptr = torch.empty(
            reduce_indptr_size, dtype=reduce_indptr_type, device=device
        )
        self._mla_reduce_final_map = torch.empty(
            reduce_final_map_size, dtype=reduce_final_map_type, device=device
        )
        self._mla_reduce_partial_map = torch.empty(
            reduce_partial_map_size,
            dtype=reduce_partial_map_type,
            device=device,
        )

        self._prev_req_extent: int = 0
        self._prev_indices_extent: int = 0
        self._prev_metadata_key: tuple | None = None

        if self.use_pcp and self.dcp_world_size > 1:
            self.pcp_dcp_shard_rows = _pcp_dcp_shard_rows(vllm_config)

    def _sparse_decode_max_split(self, max_seq_len: int) -> int:
        """Cap `max_split_per_batch` for the aiter sparse-MLA decode reduce.

        The reduce only covers the selected tokens per row (`<= topk_tokens`),
        so aiter's default (`-1` => split across every CU) over-fragments it.
        Mirror `triton_mla.py`: aim for a minimum work per split, round to a
        power of two, and cap by the CU count. Numerics are unchanged.
        """
        effective_len = min(max_seq_len, self.topk_tokens)
        min_work_per_split = 128
        ideal_splits = triton.next_power_of_2(
            max(1, effective_len // min_work_per_split)
        )
        return min(ideal_splits, self._num_compute_units)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> ROCMAiterMLASparseMetadata:
        metadata = super().build(
            common_prefix_len, common_attn_metadata, fast_build=fast_build
        )
        use_dense_prefill = (
            metadata.prefill is not None
            and metadata.prefill.route is SparseMLAPrefillRoute.DENSE_MHA
        )
        num_reqs = metadata.num_decodes if use_dense_prefill else metadata.num_reqs
        num_tokens = int(common_attn_metadata.query_start_loc_cpu[num_reqs].item())
        num_decodes = metadata.num_decodes
        num_prefills = metadata.num_prefills
        num_decode_tokens = metadata.num_decode_tokens
        starts = np.asarray(common_attn_metadata.query_start_loc_cpu, dtype=np.int32)
        seg_lengths = np.diff(starts[: num_reqs + 1])
        req_id_per_token = np.repeat(
            np.arange(seg_lengths.shape[0], dtype=np.int32), seg_lengths
        )
        # Only re-zero the shrink-tail. paged_kv_indptr is fully rewritten
        # by the cumsum below. paged_kv_indices entries past new_indices_extent
        # are never read (the attention kernel only touches the ranges
        # defined by paged_kv_indptr).
        new_req_extent = int(req_id_per_token.shape[0])
        new_indices_extent = num_tokens * self.topk_tokens
        if self._prev_req_extent > new_req_extent:
            self.req_id_per_token_buffer[new_req_extent : self._prev_req_extent].fill_(
                0
            )
        # DCP attention builds its own CSR indices: skip the paged ones.
        dcp = self.vllm_config.parallel_config.decode_context_parallel_size > 1
        if not dcp and self._prev_indices_extent > new_indices_extent:
            self.paged_kv_indices[new_indices_extent : self._prev_indices_extent].fill_(
                0
            )
        self._prev_req_extent = new_req_extent
        self._prev_indices_extent = new_indices_extent
        self.req_id_per_token_buffer[:new_req_extent].copy_(
            np_to_pinned_tensor(req_id_per_token), non_blocking=True
        )
        if not dcp:
            query_start_loc = common_attn_metadata.query_start_loc[: num_reqs + 1]
            seq_lens = common_attn_metadata.seq_lens[:num_reqs]
            sparse_seqlen = generate_sparse_seqlen_triton(
                seq_lens,
                query_start_loc,
                self.topk_tokens,
                num_tokens,
                common_attn_metadata.max_query_len,
            )

            torch.cumsum(
                sparse_seqlen, dim=0, out=self.paged_kv_indptr[1 : num_tokens + 1]
            )
            # fill_() with a value that aliases the destination clones it first.
            indptr_tail = self.paged_kv_indptr[num_tokens + 1 :]
            indptr_tail.copy_(self.paged_kv_indptr[num_tokens].expand_as(indptr_tail))

        req_id_per_token = self.req_id_per_token_buffer[:num_tokens]
        qo_indptr = self.qo_indptr[: num_tokens + 1]
        paged_kv_last_page_len = self.paged_kv_last_page_len[:num_tokens]
        paged_kv_indptr = self.paged_kv_indptr[: num_tokens + 1]
        paged_kv_indices = self.paged_kv_indices[: num_tokens * self.topk_tokens]

        # ----- Compute persistent MLA metadata -----
        # The AITER sparse decode kernel uses qseqlen=1 (each query token is
        # treated as its own batch entry). Build its persistent work metadata
        # only when AITER is selected and no layer needs the nonpersistent LSE
        # path for attention sinks. The output is a deterministic function of
        # the per-request query and context lengths (both clamped to
        # topk_tokens, past which per-token KV length saturates) and num_heads;
        # fingerprint those CPU-side and skip the launch when nothing changed.
        head_size = self.mla_dims.kv_lora_rank + self.mla_dims.qk_rope_head_dim
        use_triton_sparse = _use_rocm_sparse_triton(
            kv_cache_dtype=self.kv_cache_dtype,
            head_size=head_size,
            kv_lora_rank=self.mla_dims.kv_lora_rank,
            num_prefills=num_prefills,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            max_query_len=common_attn_metadata.max_query_len,
        )
        work_meta_data = None
        work_indptr = None
        work_info_set = None
        reduce_indptr = None
        reduce_final_map = None
        reduce_partial_map = None
        if (
            self._use_persistent_metadata
            and not dcp
            and not use_triton_sparse
            and not _use_triton_long_bf16_prefill(self._mla_kv_dtype, metadata)
            and num_tokens > 0
            and _aiter_uses_persistent_mla_decode(
                num_tokens,
                self._num_attention_heads,
                self._mla_q_dtype,
                self._mla_kv_dtype,
            )
        ):
            with gpu_sync_allowed():
                seq_lens_cpu = common_attn_metadata.seq_lens[:num_reqs].cpu().numpy()
            clamped_seq_lens = np.minimum(
                seq_lens_cpu,
                self.topk_tokens,
            )
            clamped_context_lens = np.minimum(
                seq_lens_cpu - seg_lengths,
                self.topk_tokens,
            )
            metadata_key = (
                num_tokens,
                int(common_attn_metadata.max_query_len),
                self._num_attention_heads,
                clamped_seq_lens.tobytes(),
                clamped_context_lens.tobytes(),
                seg_lengths.tobytes(),
            )
            if metadata_key != self._prev_metadata_key:
                from aiter import get_mla_metadata_v1

                max_split_per_batch = self._sparse_decode_max_split(
                    int(common_attn_metadata.max_seq_len)
                )
                get_mla_metadata_v1(
                    qo_indptr,
                    paged_kv_indptr,
                    paged_kv_last_page_len,
                    self._num_attention_heads,
                    1,
                    True,
                    self._mla_work_meta_data,
                    self._mla_work_info_set,
                    self._mla_work_indptr,
                    self._mla_reduce_indptr,
                    self._mla_reduce_final_map,
                    self._mla_reduce_partial_map,
                    page_size=1,
                    kv_granularity=16,
                    max_seqlen_qo=1,
                    uni_seqlen_qo=1,
                    fast_mode=True,
                    max_split_per_batch=max_split_per_batch,
                    dtype_q=self._mla_q_dtype,
                    dtype_kv=self._mla_kv_dtype,
                )
                self._prev_metadata_key = metadata_key
            work_meta_data = self._mla_work_meta_data
            work_indptr = self._mla_work_indptr
            work_info_set = self._mla_work_info_set
            reduce_indptr = self._mla_reduce_indptr
            reduce_final_map = self._mla_reduce_final_map
            reduce_partial_map = self._mla_reduce_partial_map

        metadata.attn_out_dtype = self.model_dtype
        metadata.req_id_per_token = req_id_per_token
        metadata.qo_indptr = qo_indptr
        metadata.paged_kv_last_page_len = paged_kv_last_page_len
        metadata.paged_kv_indices = paged_kv_indices
        metadata.paged_kv_indptr = paged_kv_indptr
        metadata.work_meta_data = work_meta_data
        metadata.work_indptr = work_indptr
        metadata.work_info_set = work_info_set
        metadata.reduce_indptr = reduce_indptr
        metadata.reduce_final_map = reduce_final_map
        metadata.reduce_partial_map = reduce_partial_map
        if num_prefills > 0 and self.use_pcp and self.dcp_world_size > 1:
            metadata.pcp_dcp_prefill_chunks = self._build_pcp_dcp_prefill_chunks(
                common_attn_metadata, num_decodes
            )
        if metadata.shardq is not None and not dcp:
            self._build_shardq_metadata(metadata)
        return metadata

    def _build_pcp_dcp_prefill_chunks(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        num_decodes: int,
    ) -> list[ROCMAiterMLASparsePCPDCPPrefillChunk]:
        """Under PCP+DCP each rank holds different prefill rows, so they attend
        over the all-gather of every rank's KV shard rather than merging
        partial outputs. A request's rows share one gathered context."""
        seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
        assert seq_lens_cpu is not None
        # A dummy batch bypasses the PCP manager: one row per request.
        row_req_idx = common_attn_metadata.req_idx
        if row_req_idx is None:
            row_req_idx = np.arange(common_attn_metadata.num_reqs)
        shard_rows_cpu = common_attn_metadata.dcp_local_seq_lens_cpu_upper_bound
        if shard_rows_cpu is None:
            shard_rows_cpu = get_dcp_local_seq_lens(
                seq_lens_cpu,
                self.dcp_world_size,
                0,
                self.cp_kv_cache_interleave_size,
            )
        row_bounds, entry_rows = gathered_prefill_shards(
            row_req_idx[num_decodes:], shard_rows_cpu[num_decodes:].numpy()
        )
        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu.numpy()
        entry_token_starts = query_start_loc_cpu[num_decodes + row_bounds]
        entry_first_rows = async_tensor_h2d(
            num_decodes + row_bounds[:-1], device=self.device
        )
        block_table = common_attn_metadata.block_table_tensor.index_select(
            0, entry_first_rows
        )

        chunks = []
        for start, end in split_prefill_chunks(
            torch.from_numpy(entry_rows), self.pcp_dcp_shard_rows
        ):
            cu_shard_rows = np.zeros(end - start + 1, dtype=np.int32)
            np.cumsum(entry_rows[start:end], out=cu_shard_rows[1:])
            entry_ids = np.repeat(
                np.arange(end - start, dtype=np.int32),
                np.diff(entry_token_starts[start : end + 1]),
            )
            chunks.append(
                ROCMAiterMLASparsePCPDCPPrefillChunk(
                    tokens=slice(
                        int(entry_token_starts[start]), int(entry_token_starts[end])
                    ),
                    block_table=block_table[start:end],
                    cu_shard_rows=async_tensor_h2d(cu_shard_rows, device=self.device),
                    entry_ids=async_tensor_h2d(entry_ids, device=self.device),
                    shard_rows=int(cu_shard_rows[-1]),
                )
            )
        return chunks

    def _build_shardq_metadata(self, metadata: ROCMAiterMLASparseMetadata) -> None:
        """Narrows the paged KV fields to this rank's ShardQ tokens."""
        assert metadata.shardq is not None and metadata.paged_kv_indptr is not None
        shard = metadata.shardq.attn_metadata
        assert isinstance(shard, ROCMAiterMLASparseMetadata)
        num_decode_tokens = metadata.shardq.num_decode_tokens
        rows = metadata.shardq.local_token_ids + num_decode_tokens
        num_rows = rows.shape[0]
        indptr = self._shardq_kv_indptr[: num_rows + 1]
        torch.cumsum(metadata.paged_kv_indptr.diff()[rows], dim=0, out=indptr[1:])
        # Past the decode tokens' entries, which the decode call remaps.
        start = num_decode_tokens * self.topk_tokens
        shard.paged_kv_indices = self.paged_kv_indices[
            start : start + num_rows * self.topk_tokens
        ]
        shard.paged_kv_indptr = indptr
        shard.qo_indptr = self.qo_indptr[: num_rows + 1]
        shard.paged_kv_last_page_len = self.paged_kv_last_page_len[:num_rows]
        shard.num_actual_tokens = num_rows
        shard.attn_out_dtype = self.model_dtype


class ROCMAiterMLASparseImpl(SparseMLACommonImpl[ROCMAiterMLASparseMetadata]):
    supports_dcp = True
    supports_shardq: ClassVar[bool] = True
    can_return_lse_for_decode = True
    use_aiter_sparse_mla = False
    use_hisparse = False

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        # MLA Specific Arguments
        topk_indices_buffer: torch.Tensor | None = None,
        indexer: "Indexer | None" = None,
        **mla_args,
    ) -> None:
        AiterMLAHelper.check_num_heads_validity(num_heads)

        sinks = mla_args.pop("sinks", None)
        if sinks is not None:
            if sinks.dtype != torch.float32:
                raise ValueError(
                    f"ROCm AITER MLA sinks must be float32, got {sinks.dtype}"
                )
            if sinks.ndim != 1 or sinks.numel() != num_heads:
                raise ValueError(
                    "ROCm AITER MLA sinks must have shape "
                    f"({num_heads},), got {tuple(sinks.shape)}"
                )
            if not sinks.is_contiguous():
                raise ValueError("ROCm AITER MLA sinks must be contiguous")
            # Each rank would add the sink mass before the DCP merge.
            if self.dcp_world_size > 1:
                raise ValueError("DCP not supported with attention sinks")
        self.sinks: torch.Tensor | None = sinks
        self._sinks_full: torch.Tensor | None = None
        super().__init__(
            num_heads,
            head_size,
            scale,
            num_kv_heads,
            alibi_slopes,
            sliding_window,
            kv_cache_dtype,
            logits_soft_cap,
            attn_type,
            kv_sharing_target_layer_name,
            indexer=indexer,
            topk_indices_buffer=topk_indices_buffer,
            **mla_args,
        )
        self.softmax_scale = scale
        if self.dcp_world_size > 1 and self.kv_cache_dtype == "mxfp4_mla":
            raise NotImplementedError("ROCm sparse DCP does not support mxfp4_mla")
        if self.kv_cache_dtype == "fp8_ds_mla":
            # aiter's sparse_mla_fwd reads fp8_ds_mla with a bf16 query only,
            # so the layer must not quantize q for it.
            self.supports_quant_query_input = False
            # The fp8_ds_mla branch of forward_mqa routes to aiter's Triton
            # sparse_mla_fwd, which reads the fp8_dsv32_mla layout on gfx950
            # and, in gfx942's native fnuz, on gfx942.
            from vllm.platforms.rocm import get_cdna_version

            if get_cdna_version() not in (3, 4):
                raise NotImplementedError(
                    "ROCM_AITER_MLA_SPARSE with kv_cache_dtype=fp8_ds_mla "
                    "requires gfx942 or gfx950 (aiter Triton sparse_mla_fwd, "
                    "fp8_dsv32_mla layout)."
                )
            if self.pcp_world_size > 1 and self.dcp_world_size > 1:
                raise ValueError(_PCP_DCP_FP8_DS_MLA_REASON)
        # Dense-MHA prefill gathers cache rows into a bf16 workspace and would
        # misread packed mxfp4_mla rows.
        self.supports_dense_mha_prefill = (  # type: ignore[misc]
            sinks is None and kv_cache_dtype not in _PACKED_LATENT_DTYPES
        )
        self.masked_mha_available = False

        vllm_config = get_current_vllm_config()
        self.owns_indexer: bool = indexer is not None
        self.dcp_scores = getattr(indexer, "dcp_scores", None)
        if (
            self.dcp_world_size > 1
            and self.dcp_scores is not None
            and self.kv_cache_dtype not in _PACKED_ROW_DCP_DTYPES
        ):
            # Score-only DCP decode leaves rank-local top-k indices, which
            # only the packed-row DCP branch of forward_mqa consumes.
            raise NotImplementedError(
                "ROCm sparse DCP with indexer dcp_scores requires fp8_ds_mla "
                "or octave3_mla"
            )
        self.index_epoch: int = _index_epoch(
            self.topk_indices_buffer, self.owns_indexer
        )
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        q_concat_shape = (max_tokens, num_heads, head_size)
        (self.q_concat_buffer,) = current_workspace_manager().get_simultaneous(
            (q_concat_shape, vllm_config.model_config.dtype),
        )
        self.qk_rope_head_dim: int = mla_args["qk_rope_head_dim"]
        rank = self.kv_lora_rank
        if kv_cache_dtype in _PACKED_LATENT_DTYPES and (
            rank < 128 or rank & (rank - 1)
        ):
            # The read loads each packed row as int32 words into one
            # power-of-two tile.
            raise ValueError(
                f"{kv_cache_dtype} needs kv_lora_rank to be a power of two >= 128, "
                f"got {rank}"
            )
        if kv_cache_dtype == "mxfp4_mla" and self.qk_rope_head_dim != 0:
            raise ValueError(
                f"{kv_cache_dtype} stores only the latent, so it needs a rope-free "
                f"(NoPE) model; got qk_rope_head_dim={self.qk_rope_head_dim}"
            )

        self.pcp_dcp_kv_gather = self.pcp_world_size > 1 and self.dcp_world_size > 1
        if self.pcp_dcp_kv_gather:
            if not kv_cache_dtype.startswith("fp8"):
                raise ValueError(_PCP_DCP_BF16_KV_REASON)
            shard_rows = _pcp_dcp_shard_rows(vllm_config)
            row_bytes = head_size * (1 if kv_cache_dtype.startswith("fp8") else 2)
            self.pcp_dcp_workspace_specs = (
                ((shard_rows, row_bytes), torch.uint8),
                ((self.dcp_world_size * shard_rows, row_bytes), torch.uint8),
            )
            current_workspace_manager().get_simultaneous(*self.pcp_dcp_workspace_specs)
        triton_lane_declined: str | None = None
        if rocm_aiter_ops.is_triton_sparse_mla_enabled():
            triton_lane_declined = self._aiter_sparse_mla_unsupported_reason(
                vllm_config
            )
            if triton_lane_declined is None:
                self.use_aiter_sparse_mla = True
            else:
                logger.warning_once(
                    "VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA is set, but %s; "
                    "using the default sparse MLA path instead.",
                    triton_lane_declined,
                )
        # Without the Triton lane, AITER's decode kernel is the only path left.
        reason = ROCMAiterMLASparseBackend.fp8_row_layout_unsupported_reason(
            rank + self.qk_rope_head_dim,
            kv_cache_dtype,
            self.use_aiter_sparse_mla,
        )
        if reason is not None:
            if triton_lane_declined is not None:
                reason = (
                    f"{reason} (the Triton lane was declined: {triton_lane_declined})"
                )
            raise ValueError(reason)

        # ShardQ queries carry every rank's heads; only Triton takes any count.
        # octave3_mla is validated with head-sharded prefill only (the check
        # below would also exclude it; this keeps it explicit).
        self.use_shardq = (
            self.use_shardq
            and kv_cache_dtype != "octave3_mla"
            and (kv_cache_dtype == "fp8_ds_mla" or self.use_aiter_sparse_mla)
        )
        # Below this tile, ShardQ's all-head query covers more heads per KV
        # read; at or above it, ShardQ only adds the exchange. Per-tensor fp8
        # tiles wider and is unmeasured, so it stays off there too.
        if self.use_shardq and self.num_heads >= AITER_SPARSE_MLA_HEAD_TILE:
            logger.info_once(
                "Disabling sparse MLA ShardQ: %d local heads already fill "
                "AITER's %d-head tile, so ShardQ adds only exchange cost.",
                self.num_heads,
                AITER_SPARSE_MLA_HEAD_TILE,
            )
            self.use_shardq = False

        self.use_hisparse = isinstance(self.index_group, HiSparseMLAIndexGroup)
        if self.use_hisparse:
            # The DeepSeek V3.2 AMD model picks this backend without the
            # selector, so run the selector's HiSparse check here as well.
            reason = ROCMAiterMLASparseBackend.hisparse_unsupported_reason(
                self.kv_lora_rank + self.qk_rope_head_dim,
                vllm_config.model_config.dtype,
                self.kv_cache_dtype,
                self.sinks is not None,
            )
            if reason is not None:
                raise NotImplementedError(f"ROCM_AITER_MLA_SPARSE: {reason}.")
            # Ragged index stream over the hot buffer (or the staged prefill
            # rows), rebuilt per call from the index group's physical top-k.
            assert self.topk_indices_buffer is not None
            # The query is requested with them: q_concat_buffer starts at the
            # same workspace offset, so the index stream would overwrite it.
            self._hisparse_scratch_specs = (
                (q_concat_shape, vllm_config.model_config.dtype),
                ((max_tokens + 1,), torch.int32),
                ((max_tokens * self.topk_indices_buffer.shape[1],), torch.int32),
            )
            current_workspace_manager().get_simultaneous(*self._hisparse_scratch_specs)

    def process_weights_after_loading(self, act_dtype: torch.dtype) -> None:
        super().process_weights_after_loading(act_dtype)
        if self.sinks is None or not self.use_shardq:
            return
        self._sinks_full = gather_full_sinks_(self.sinks, self._sinks_full)

    def _attn_sink(self, q: torch.Tensor) -> torch.Tensor | None:
        """Returns the sinks for the heads of `q`."""
        return self.sinks if q.shape[1] == self.num_heads else self._sinks_full

    def _aiter_sparse_mla_unsupported_reason(
        self, vllm_config: VllmConfig
    ) -> str | None:
        model_dtype = vllm_config.model_config.dtype
        if model_dtype != torch.bfloat16:
            return f"the model dtype is {model_dtype}, not bfloat16"
        cache_dtype = self.kv_cache_dtype
        if cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3"):
            return f"kv-cache dtype {cache_dtype!r} is neither bfloat16 nor e4m3 fp8"
        # Context parallelism merges each rank's partials with a per-token LSE.
        if self.dcp_world_size > 1 or self.pcp_world_size > 1:
            return "context parallelism is not supported"
        return None

    def do_kv_cache_update(
        self,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        kv_cache_dtype: str,
        k_scale: torch.Tensor,
        skip_scale: bool = False,
    ) -> None:
        if kv_cache_dtype not in _PACKED_LATENT_DTYPES:
            return super().do_kv_cache_update(
                kv_c_normed,
                k_pe,
                kv_cache,
                slot_mapping,
                kv_cache_dtype,
                k_scale,
                skip_scale,
            )
        if kv_cache.numel() == 0:
            return
        if kv_cache_dtype == "octave3_mla":
            store_octave3_mla(kv_c_normed, slot_mapping.flatten(), kv_cache, k_pe)
            return
        assert k_pe.numel() == 0, (
            f"{kv_cache_dtype} expects a rope-free latent, got k_pe with "
            f"{k_pe.numel()} elements"
        )
        _PACKED_LATENT_DTYPES[kv_cache_dtype][1](
            kv_c_normed, slot_mapping.flatten(), kv_cache
        )

    def record_logical_topk_ready(self) -> None:
        # Only the HiSparse top-k conversion waits on this event.
        if self.use_hisparse:
            super().record_logical_topk_ready()

    def _forward_mla(
        self,
        layer: AttentionLayer,
        q: torch.Tensor,  # [sq, heads, d_qk]
        kv_c_and_k_pe_cache: torch.Tensor,  # [blocks, heads, d_qk]
        attn_metadata: ROCMAiterMLASparseMetadata,
        kv_indptr: torch.Tensor | None = None,
        kv_indices: torch.Tensor | None = None,
        num_heads: int | None = None,
        need_lse: bool = False,
        block_stride_rows: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        num_tokens = q.shape[0]
        # DCP may hand in the query heads of its whole group.
        num_heads = num_heads or self.num_heads
        base_mla_num_heads = AiterMLAHelper.get_actual_mla_num_heads(num_heads)
        mla_num_heads = base_mla_num_heads
        need_lse = need_lse or self.sinks is not None
        from vllm.platforms.rocm import on_gfx942

        # Keep sink attention available for dtypes/head shapes without an
        # AITER return-LSE kernel. Sink layers never need persistent metadata.
        triton_sink_fallback = (
            self.sinks is not None
            and q.dtype == kv_c_and_k_pe_cache.dtype
            and (
                q.dtype == torch.float16
                or (
                    q.dtype == torch.bfloat16
                    and (
                        mla_num_heads > 128
                        or (on_gfx942() and 32 < mla_num_heads <= 64)
                    )
                )
            )
        )

        # Sink attention has its own Triton/LSE dispatch below.
        triton_prefill_fallback = not need_lse and _use_triton_long_bf16_prefill(
            kv_c_and_k_pe_cache.dtype, attn_metadata
        )
        if (
            triton_sink_fallback
            or triton_prefill_fallback
            or _use_rocm_sparse_triton(
                kv_cache_dtype=self.kv_cache_dtype,
                head_size=q.shape[-1],
                kv_lora_rank=self.kv_lora_rank,
                num_prefills=attn_metadata.num_prefills,
                num_decodes=attn_metadata.num_decodes,
                num_decode_tokens=attn_metadata.num_decode_tokens,
                max_query_len=attn_metadata.max_query_len,
            )
        ):
            output = torch.empty(
                [num_tokens, q.shape[1], self.kv_lora_rank],
                dtype=attn_metadata.attn_out_dtype,
                device=q.device,
            )
            triton_sinks = None
            if self.sinks is not None:
                triton_sinks = AiterMLAHelper.get_mla_padded_q(
                    self.num_heads,
                    self.sinks.reshape(1, self.num_heads, 1),
                    q.shape[1],
                ).reshape(-1)
            packed = _PACKED_LATENT_DTYPES.get(self.kv_cache_dtype)
            row_width = (
                packed[0](self.kv_lora_rank + self.qk_rope_head_dim)
                if packed
                else q.shape[-1]
            )
            kv = kv_c_and_k_pe_cache.view(-1, 1, row_width)
            if kv_indptr is None:
                kv_indptr = attn_metadata.paged_kv_indptr
                kv_indices = attn_metadata.paged_kv_indices
            assert kv_indptr is not None
            # octave3_mla: q and the output are already in the cache's
            # rotated latent space (R is absorbed into W_UK / W_UV).
            decode_num_splits = (
                rocm_sparse_decode_bf16_num_splits(
                    num_tokens,
                    q.shape[1],
                    min(attn_metadata.max_seq_len, attn_metadata.topk_tokens),
                )
                # Split-K writes the full K row as V; only valid without rope.
                if attn_metadata.num_decode_tokens == num_tokens
                and q.shape[-1] == self.kv_lora_rank
                else 1
            )
            if decode_num_splits > 1:
                rocm_sparse_attn_decode_bf16(
                    q=q,
                    kv=kv,
                    scale=self.scale,
                    head_dim=q.shape[-1],
                    nope_head_dim=self.kv_lora_rank,
                    rope_head_dim=q.shape[-1] - self.kv_lora_rank,
                    attn_sink=triton_sinks,
                    output=output,
                    ragged_indices=kv_indices,
                    ragged_indptr=kv_indptr,
                    num_splits=decode_num_splits,
                    kv_cache_dtype=self.kv_cache_dtype,
                )
            else:
                nd = attn_metadata.num_decode_tokens
                expand = (
                    self.kv_cache_dtype == "octave3_mla"
                    and attn_metadata.num_prefills > 0
                    and block_stride_rows is not None
                    and _octave3_expand_pays(
                        num_tokens - nd,
                        attn_metadata.num_prefills
                        * _octave3_prefill_len(attn_metadata),
                    )
                    and not torch.cuda.is_current_stream_capturing()
                    and kv_indices is attn_metadata.paged_kv_indices
                )
                # With `expand`, the prefill tokens read their requests' rows
                # expanded to BF16 once instead of unpacking them per query.
                parts = [
                    (
                        0,
                        nd if expand else num_tokens,
                        kv,
                        self.kv_cache_dtype,
                        kv_indices,
                    )
                ]
                if expand:
                    assert block_stride_rows is not None
                    rows, remapped = _octave3_prefill_rows(
                        kv,
                        attn_metadata,
                        self.kv_lora_rank + self.qk_rope_head_dim,
                        block_stride_rows,
                    )
                    parts.append((nd, num_tokens, rows, "auto", remapped))
                for lo, hi, part_kv, part_dtype, part_indices in parts:
                    if lo == hi:
                        continue
                    if part_dtype == "auto" and self.qk_rope_head_dim and expand:
                        # Expanded 576-wide BF16 rows: AITER's sparse MLA reads
                        # latent + rope natively (the generic kernel pads to 1024).
                        rocm_aiter_ops.triton_sparse_mla_fwd(
                            q[lo:hi],
                            part_kv.view(-1, 1, 1, q.shape[-1]),
                            output[lo:hi],
                            self.scale,
                            kv_indptr[lo : hi + 1],
                            part_indices,
                            kv_lora_rank=self.kv_lora_rank,
                            qk_rope_head_dim=self.qk_rope_head_dim,
                            has_invalid=True,
                        )
                        continue
                    rocm_sparse_attn_prefill(
                        q=q[lo:hi],
                        kv=part_kv,
                        indices=None,
                        topk_length=None,
                        scale=self.scale,
                        head_dim=q.shape[-1],
                        nope_head_dim=self.kv_lora_rank,
                        rope_head_dim=q.shape[-1] - self.kv_lora_rank,
                        attn_sink=triton_sinks,
                        output=output[lo:hi],
                        ragged_indices=part_indices,
                        ragged_indptr=kv_indptr[lo : hi + 1],
                        kv_cache_dtype=part_dtype,
                    )
            output = AiterMLAHelper.get_mla_unpadded_o(self.num_heads, output)
            return output, None

        # AITER's nonpersistent dispatch (LSE or DCP ragged rows) has discrete
        # head kernels.
        supported_head_buckets: tuple[int, ...] | None = None
        head_dtype_name = ""
        if need_lse or kv_indptr is not None:
            if (
                q.dtype == torch.bfloat16
                and kv_c_and_k_pe_cache.dtype == torch.bfloat16
            ):
                # gfx942 has no BF16 64-head split-KV stage-1 kernel (lse:0).
                supported_head_buckets = (
                    (16, 32, 128) if on_gfx942() else (16, 32, 64, 128)
                )
                head_dtype_name = "BF16"
            elif (
                q.dtype == current_platform.fp8_dtype()
                and kv_c_and_k_pe_cache.dtype == current_platform.fp8_dtype()
            ):
                # Only gfx950 has the 64-head FP8 no-LSE kernel.
                supported_head_buckets = (
                    (16, 128) if need_lse or on_gfx942() else (16, 64, 128)
                )
                head_dtype_name = "FP8"
            else:
                raise ValueError(
                    "ROCm AITER MLA with attention sinks or DCP requires query "
                    "and KV to both use BF16 or both use FP8, got "
                    f"query={q.dtype}, KV={kv_c_and_k_pe_cache.dtype}"
                )

        if supported_head_buckets is not None:
            from vllm.platforms.rocm import on_mi3xx

            if on_mi3xx():
                supported_heads = next(
                    (
                        heads
                        for heads in supported_head_buckets
                        if heads >= mla_num_heads
                    ),
                    None,
                )
                if supported_heads is None:
                    raise ValueError(
                        "ROCm AITER MLA with attention sinks or DCP supports at "
                        f"most 128 padded local {head_dtype_name} heads; increase "
                        "tensor_parallel_size"
                    )
                if supported_heads != mla_num_heads:
                    q = AiterMLAHelper.get_mla_padded_q(
                        mla_num_heads, q, supported_heads
                    )
                    mla_num_heads = supported_heads
        output = torch.empty(
            [num_tokens, mla_num_heads, self.kv_lora_rank],
            dtype=attn_metadata.attn_out_dtype,
            device=q.device,
        )

        if kv_indptr is None:
            kv_indptr = attn_metadata.paged_kv_indptr
            kv_indices = attn_metadata.paged_kv_indices
        assert kv_indptr is not None
        if need_lse:
            # gfx942 has no persistent MLA code object that writes final LSE.
            # The split-KV path consumes the same ragged-index layout.
            assert attn_metadata.qo_indptr is not None
            assert attn_metadata.paged_kv_last_page_len is not None
            lse = rocm_aiter_ops.mla_decode_fwd_lse(
                q,
                kv_c_and_k_pe_cache,
                output,
                self.scale,
                attn_metadata.qo_indptr[: num_tokens + 1],
                1,
                kv_indptr,
                kv_indices,
                attn_metadata.paged_kv_last_page_len[:num_tokens],
                q_scale=layer._q_scale,
                kv_scale=layer._k_scale,
            )
        else:
            # Preserve the persistent work-stealing fast path for models that
            # do not use sinks.
            mla_kwargs: dict = dict(
                q_scale=layer._q_scale,
                kv_scale=layer._k_scale,
            )
            if attn_metadata.work_meta_data is not None:
                mla_kwargs.update(
                    work_meta_data=attn_metadata.work_meta_data,
                    work_indptr=attn_metadata.work_indptr,
                    work_info_set=attn_metadata.work_info_set,
                    reduce_indptr=attn_metadata.reduce_indptr,
                    reduce_final_map=attn_metadata.reduce_final_map,
                    reduce_partial_map=attn_metadata.reduce_partial_map,
                )

            assert attn_metadata.qo_indptr is not None
            assert attn_metadata.paged_kv_last_page_len is not None
            rocm_aiter_ops.mla_decode_fwd(
                q,
                kv_c_and_k_pe_cache,
                output,
                self.scale,
                attn_metadata.qo_indptr[: kv_indptr.shape[0]],
                1,
                kv_indptr,
                kv_indices,
                attn_metadata.paged_kv_last_page_len[: kv_indptr.shape[0] - 1],
                **mla_kwargs,
            )
            lse = None

        if mla_num_heads != base_mla_num_heads:
            if mla_num_heads % base_mla_num_heads == 0:
                head_stride = mla_num_heads // base_mla_num_heads
                output = output[:, ::head_stride]
                if lse is not None:
                    lse = lse[:, ::head_stride]
            else:
                output = output[:, :base_mla_num_heads]
                if lse is not None:
                    lse = lse[:, :base_mla_num_heads]

        output = AiterMLAHelper.get_mla_unpadded_o(num_heads, output)
        if lse is not None:
            lse = AiterMLAHelper.get_mla_unpadded_o(
                num_heads, lse.unsqueeze(-1)
            ).squeeze(-1)

        if lse is not None:
            # AITER can return NaN output/LSE for rows without keys. Give them
            # (0, -inf), the identity of the DCP merge and of the sink scaling.
            has_keys = (kv_indptr[1:] > kv_indptr[:-1]).unsqueeze(-1)
            lse = torch.where(has_keys, lse, float("-inf"))
            output = torch.where(has_keys.unsqueeze(-1), output, 0.0)

        if self.sinks is not None:
            assert lse is not None
            sink_lse = torch.logaddexp(lse, self.sinks)
            sink_scale = torch.exp(lse - sink_lse)
            output = (output.float() * sink_scale.unsqueeze(-1)).to(output.dtype)
            lse = sink_lse

        return output, lse

    def _forward_mla_aiter(
        self,
        layer: AttentionLayer,
        q: torch.Tensor,  # [sq, heads, d_qk], not head-padded
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: ROCMAiterMLASparseMetadata,
    ) -> torch.Tensor:
        """_forward_mla on aiter's Triton sparse MLA kernel.

        Reads the same index stream, but needs no q head padding and no
        persistent metadata, and its launch depends on shapes only, so it is
        CUDA-graph capturable.
        """
        num_actual_tokens = attn_metadata.num_actual_tokens
        output = torch.empty(
            [q.shape[0], q.shape[1], self.kv_lora_rank],
            dtype=attn_metadata.attn_out_dtype,
            device=q.device,
        )
        q = q[:num_actual_tokens]
        assert attn_metadata.paged_kv_indptr is not None
        rocm_aiter_ops.triton_sparse_mla_fwd(
            q,
            kv_c_and_k_pe_cache.view(-1, 1, 1, q.shape[-1]),
            output[:num_actual_tokens],
            self.scale,
            attn_metadata.paged_kv_indptr[: q.shape[0] + 1],
            attn_metadata.paged_kv_indices,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            q_scale=layer._q_scale,
            kv_scale=layer._k_scale,
            attn_sink=self._attn_sink(q),
            # triton_convert_req_index_to_global_index writes 0, never -1,
            # for an invalid top-k entry, so no slot in the stream is negative.
            has_invalid=False,
        )
        return output

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: ROCMAiterMLASparseMetadata,
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # NOTE(lucas): for the sparse FlashMLA kernels the kernels want to use
        # MQA 576/512 approach for both prefill and decode

        if self.use_hisparse:
            # The common path resolves top-k into the hot buffer and calls
            # _forward_mqa_kernel.
            return super().forward_mqa(q, kv_c_and_k_pe_cache, attn_metadata, layer)

        fp8_attention = self.kv_cache_dtype.startswith("fp8")
        # fp8_ds_mla is an opaque per-token byte format (fp8 latent + per-128
        # fp32 scales + bf16 rope); only the Triton sparse MLA kernel reads it,
        # and it wants a bf16 query.
        fp8_ds_mla_cache = self.kv_cache_dtype == "fp8_ds_mla"
        if isinstance(q, tuple):
            ql_nope, q_pe = q
            if fp8_attention and not fp8_ds_mla_cache:
                q = layer._decode_concat_quant_fp8_op(  # type: ignore[attr-defined]
                    ql_nope, q_pe, layer._q_scale
                )
            else:
                q = self.q_concat_buffer[: ql_nope.shape[0]]
                if q_pe.shape[-1] == 0:
                    q.copy_(ql_nope)
                elif q.dtype == torch.float16:
                    torch.cat((ql_nope, q_pe), dim=-1, out=q)
                else:
                    ops.concat_mla_q(ql_nope, q_pe, q)

        num_actual_toks = q.shape[0]

        kv_cache = kv_c_and_k_pe_cache
        kv_c_and_k_pe_cache, block_stride_rows = flat_kv_row_view(
            kv_c_and_k_pe_cache, attn_metadata.block_size
        )
        if fp8_attention and not fp8_ds_mla_cache:
            kv_c_and_k_pe_cache = kv_c_and_k_pe_cache.view(current_platform.fp8_dtype())
            if q.dtype != current_platform.fp8_dtype():
                original_q_shape = q.shape
                q, _ = ops.scaled_fp8_quant(q.view(q.shape[0], -1), layer._q_scale)
                q = q.view(original_q_shape)

        # Plain 576-wide rows take the LSE-merge DCP path; packed fp8_ds_mla and
        # octave3_mla rows take the packed-row DCP branch below.
        if (
            self.dcp_world_size > 1
            and self.kv_cache_dtype not in _PACKED_ROW_DCP_DTYPES
        ):
            return self._forward_dcp(
                layer,
                q,
                kv_cache,
                kv_c_and_k_pe_cache,
                block_stride_rows,
                attn_metadata,
            )

        if self.dcp_world_size > 1:
            assert self.topk_indices_buffer is not None
            score_only = self.dcp_scores is not None and not attn_metadata.num_prefills
            if score_only:
                from vllm.distributed import get_dcp_group

                assert self.dcp_scores is not None

                scores = (
                    get_dcp_group()
                    .all_gather(
                        self.dcp_scores[:num_actual_toks].view(torch.int32), dim=1
                    )
                    .view(torch.float32)
                )
                token_pages = attn_metadata._dcp_token_pages
                if token_pages is None or token_pages.shape[0] != num_actual_toks:
                    token_pages = attn_metadata.block_table[
                        attn_metadata.req_id_per_token[:num_actual_toks]
                    ]
                    attn_metadata._dcp_token_pages = token_pages
                packed, indptr = merge_dcp_scores(
                    scores,
                    self.topk_indices_buffer[:num_actual_toks],
                    token_pages,
                    self.dcp_rank,
                    self.dcp_world_size,
                    attn_metadata.block_size,
                    block_stride_rows,
                )
                compact = True
            else:
                indices = triton_filter_and_convert_dcp_index(
                    attn_metadata.req_id_per_token[:num_actual_toks],
                    attn_metadata.block_table,
                    self.topk_indices_buffer[:num_actual_toks],
                    self.dcp_world_size,
                    self.dcp_rank,
                    attn_metadata.cp_kv_cache_interleave_size,
                    BLOCK_SIZE=attn_metadata.block_size,
                    BLOCK_STRIDE_ROWS=block_stride_rows,
                    NUM_TOPK_TOKENS=attn_metadata.topk_tokens,
                    compact_valid_to_front=False,
                )
                compact = attn_metadata.num_prefills == 0
                if compact:
                    indptr, packed = _compact_dcp_indices(indices)
                else:
                    indptr = (
                        torch.arange(
                            num_actual_toks + 1, dtype=torch.int32, device=q.device
                        )
                        * attn_metadata.topk_tokens
                    )
                    packed = cast(torch.Tensor, indices).flatten()
            if self.kv_cache_dtype == "octave3_mla":
                return self._forward_octave3_dcp(
                    q,
                    kv_c_and_k_pe_cache,
                    attn_metadata,
                    indptr,
                    packed,
                    compact,
                    block_stride_rows,
                )
            output = torch.empty(
                (q.shape[0], q.shape[1], self.kv_lora_rank),
                dtype=attn_metadata.attn_out_dtype,
                device=q.device,
            )
            lse = rocm_aiter_ops.triton_sparse_mla_fwd(
                q,
                kv_c_and_k_pe_cache.view(torch.uint8).unsqueeze(1),
                output,
                self.scale,
                indptr,
                packed,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                has_invalid=not compact,
                return_lse=True,
            )
            return output, lse

        # Indexer layers may rewrite their buffer, so always remap. Non-indexer
        # layers have their own KV cache group: remap once per indexer write.
        if (
            self.owns_indexer
            or attn_metadata.remapped_epoch != self.index_epoch
            or attn_metadata.remapped_buf is not self.topk_indices_buffer
        ):
            # Get topk indices
            assert self.topk_indices_buffer is not None
            topk_start = attn_metadata.topk_start
            topk_indices = fit_kpool_indices_to_aiter(
                self.topk_indices_buffer[topk_start : topk_start + num_actual_toks],
                attn_metadata.topk_tokens,
            )

            triton_convert_req_index_to_global_index(
                attn_metadata.req_id_per_token[:num_actual_toks],
                attn_metadata.block_table,
                topk_indices,
                attn_metadata.paged_kv_indptr,
                attn_metadata.paged_kv_indices,
                BLOCK_SIZE=attn_metadata.block_size,
                BLOCK_STRIDE_ROWS=block_stride_rows,
                NUM_TOPK_TOKENS=attn_metadata.topk_tokens,
            )
            attn_metadata.remapped_buf = self.topk_indices_buffer
            attn_metadata.remapped_epoch = self.index_epoch

        if fp8_ds_mla_cache:
            if q.dtype != torch.bfloat16:
                # A packed fp8 query would need a q_scale the aiter wrapper
                # does not accept; only the dequantized bf16 form is supported.
                raise NotImplementedError(
                    f"fp8_ds_mla sparse MLA requires a bf16 query, got {q.dtype}"
                )
            assert attn_metadata.paged_kv_indptr is not None
            output = torch.empty(
                [q.shape[0], q.shape[1], self.kv_lora_rank],
                dtype=attn_metadata.attn_out_dtype,
                device=q.device,
            )
            rocm_aiter_ops.triton_sparse_mla_fwd(
                q,
                # The packed DSA record is 656 bytes wide, not the 576 of a
                # plain QK row, so aiter only recognises it as a 3-D block
                # cache. One record per block keeps the slot numbering the
                # index stream already uses.
                kv_c_and_k_pe_cache.view(torch.uint8).unsqueeze(1),
                output,
                self.scale,
                attn_metadata.paged_kv_indptr[: q.shape[0] + 1],
                attn_metadata.paged_kv_indices,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                # triton_convert_req_index_to_global_index writes 0, never -1,
                # for an invalid top-k entry, so no slot in the stream is
                # negative.
                has_invalid=False,
                attn_sink=self._attn_sink(q),
            )
            return output, None

        if self.use_aiter_sparse_mla:
            output = self._forward_mla_aiter(
                layer, q, kv_c_and_k_pe_cache, attn_metadata
            )
            return output, None
        mla_padded_q = AiterMLAHelper.get_mla_padded_q(self.num_heads, q)
        return self._forward_mla(
            layer,
            mla_padded_q,
            kv_c_and_k_pe_cache.unsqueeze(1),
            attn_metadata,
            block_stride_rows=block_stride_rows,
        )

    def _forward_octave3_dcp(
        self,
        q: torch.Tensor,
        kv_rows: torch.Tensor,
        attn_metadata: ROCMAiterMLASparseMetadata,
        indptr: torch.Tensor,
        indices: torch.Tensor,
        compact: bool,
        block_stride_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attend this rank's packed octave3 rows of each token's top-k and
        return the LSE for the DCP merge."""
        num_tokens = q.shape[0]
        nd = attn_metadata.num_decode_tokens
        output = torch.empty(
            (num_tokens, q.shape[1], self.kv_lora_rank),
            dtype=attn_metadata.attn_out_dtype,
            device=q.device,
        )
        lse = torch.empty(
            (num_tokens, q.shape[1]), dtype=torch.float32, device=q.device
        )
        # Prefill tokens attend over their requests' rank-local rows expanded
        # to BF16 once, through AITER's sparse MLA.
        local_positions = _dcp_local_positions(
            _octave3_prefill_len(attn_metadata),
            self.dcp_world_size,
            attn_metadata.cp_kv_cache_interleave_size,
        )
        expand = (
            attn_metadata.num_prefills > 0
            and nd < num_tokens
            and not compact
            and _octave3_expand_pays(
                num_tokens - nd, attn_metadata.num_prefills * local_positions
            )
            and not torch.cuda.is_current_stream_capturing()
        )
        # Decode tokens hold ~topk / dcp local rows each: split-K to ~256
        # programs keeps one program per query and head block from walking
        # them serially.
        splits = 1
        if nd > 0:
            want = 256 // (nd * triton.cdiv(q.shape[1], 16))
            while splits * 2 <= min(want, 8):
                splits *= 2
        lo = 0
        if splits > 1:
            rocm_sparse_attn_decode_bf16(
                q=q[:nd],
                kv=kv_rows.unsqueeze(1),
                scale=self.scale,
                head_dim=q.shape[-1],
                nope_head_dim=self.kv_lora_rank,
                rope_head_dim=self.qk_rope_head_dim,
                attn_sink=None,
                output=output[:nd],
                ragged_indices=indices,
                ragged_indptr=indptr[: nd + 1],
                num_splits=splits,
                kv_cache_dtype="octave3_mla",
                lse=lse[:nd],
            )
            lo = nd
        hi = nd if expand else num_tokens
        if hi > lo:
            _rocm_sparse_attn_prefill_ragged_triton(
                q=q[lo:hi],
                kv=kv_rows,
                indices=indices,
                indptr=indptr[lo : hi + 1],
                scale=self.scale,
                attn_sink=None,
                nope_head_dim=self.kv_lora_rank,
                rope_head_dim=self.qk_rope_head_dim,
                out=output[lo:hi],
                packed_kv=2,
                lse=lse[lo:hi],
            )
        if expand:
            topk = attn_metadata.topk_tokens
            rows, remapped = _octave3_prefill_rows(
                kv_rows,
                attn_metadata,
                self.kv_lora_rank + self.qk_rope_head_dim,
                block_stride_rows,
                num_positions=local_positions,
                indices=indices[nd * topk : num_tokens * topk],
            )
            lse[nd:] = rocm_aiter_ops.triton_sparse_mla_fwd(
                q[nd:],
                rows.view(-1, 1, 1, q.shape[-1]),
                output[nd:],
                self.scale,
                indptr[: num_tokens - nd + 1],
                remapped,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                has_invalid=True,
                return_lse=True,
            )
        return output, lse

    def _attend_selected(
        self,
        layer: AttentionLayer,
        q: torch.Tensor,
        kv_rows: torch.Tensor,
        attn_metadata: ROCMAiterMLASparseMetadata,
        indices: torch.Tensor,
        counts: torch.Tensor,
        need_lse: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Attend each row's first `counts` slots of `indices` in `kv_rows`."""
        kv_indices, kv_indptr = build_ragged_indices_from_dense(indices, counts)
        return self._forward_mla(
            layer,
            AiterMLAHelper.get_mla_padded_q(q.shape[1], q),
            kv_rows.unsqueeze(1),
            attn_metadata,
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            num_heads=q.shape[1],
            need_lse=need_lse,
        )

    def _forward_dcp(
        self,
        layer: AttentionLayer,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        kv_rows: torch.Tensor,
        block_stride_rows: int,
        attn_metadata: ROCMAiterMLASparseMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attend this rank's KV shard and return the LSE for the DCP merge.

        Under PCP+DCP only the decode rows merge; the prefill rows differ per
        rank and attend over the all-gather of their context instead.
        """
        assert self.topk_indices_buffer is not None
        num_tokens = q.shape[0]
        topk_tokens = attn_metadata.topk_tokens
        topk_indices = fit_kpool_indices_to_aiter(
            self.topk_indices_buffer[:num_tokens], topk_tokens
        )
        num_local = (
            attn_metadata.num_decode_tokens if self.pcp_dcp_kv_gather else num_tokens
        )
        output = q.new_empty(
            (num_tokens, q.shape[1], self.kv_lora_rank),
            dtype=attn_metadata.attn_out_dtype,
        )
        lse = output.new_empty((0, q.shape[1]), dtype=torch.float32)
        if num_local > 0:
            local_indices, counts = triton_filter_and_convert_dcp_index(
                attn_metadata.req_id_per_token[:num_local],
                attn_metadata.block_table,
                topk_indices[:num_local],
                dcp_size=self.dcp_world_size,
                dcp_rank=self.dcp_rank,
                cp_kv_cache_interleave_size=attn_metadata.cp_kv_cache_interleave_size,
                BLOCK_SIZE=attn_metadata.block_size,
                BLOCK_STRIDE_ROWS=block_stride_rows,
                NUM_TOPK_TOKENS=topk_tokens,
                return_valid_counts=True,
            )
            output[:num_local], lse = self._attend_selected(
                layer, q[:num_local], kv_rows, attn_metadata, local_indices, counts
            )
        for chunk in attn_metadata.pcp_dcp_prefill_chunks or ():
            output[chunk.tokens] = self._forward_pcp_dcp_prefill_chunk(
                layer,
                q,
                kv_cache.view(kv_rows.dtype),
                attn_metadata,
                topk_indices,
                chunk,
            )
        return output, lse

    def _forward_pcp_dcp_prefill_chunk(
        self,
        layer: AttentionLayer,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: ROCMAiterMLASparseMetadata,
        topk_indices: torch.Tensor,
        chunk: ROCMAiterMLASparsePCPDCPPrefillChunk,
    ) -> torch.Tensor:
        """All-gather the chunk's KV shards and attend its rows' global top-k."""
        shard_ws, gathered_ws = current_workspace_manager().get_simultaneous(
            *self.pcp_dcp_workspace_specs
        )
        shard = shard_ws[: chunk.shard_rows]
        gathered = gathered_ws[: self.dcp_world_size * chunk.shard_rows]
        ops.cp_gather_cache(
            kv_cache.view(torch.uint8),
            shard,
            chunk.block_table,
            chunk.cu_shard_rows,
            chunk.block_table.shape[0],
        )
        dist.all_gather_into_tensor(gathered, shard, group=get_dcp_group().device_group)

        tokens = chunk.tokens
        indices, counts = convert_req_index_with_workspace(
            attn_metadata.req_id_per_token[tokens],
            attn_metadata.block_table,
            topk_indices[tokens],
            BLOCK_SIZE=attn_metadata.block_size,
            NUM_TOPK_TOKENS=topk_indices.shape[1],
            HAS_PREFILL_WORKSPACE=True,
            prefill_workspace_request_ids=chunk.entry_ids,
            prefill_workspace_starts=chunk.cu_shard_rows,
            prefill_workspace_rank_stride=chunk.shard_rows,
            dcp_size=self.dcp_world_size,
            dcp_rank=self.dcp_rank,
            cp_kv_cache_interleave_size=attn_metadata.cp_kv_cache_interleave_size,
            return_valid_counts=True,
        )
        output, _ = self._attend_selected(
            layer,
            q[tokens],
            gathered.view(kv_cache.dtype),
            attn_metadata,
            indices,
            counts,
            need_lse=False,
        )
        return output

    def _forward_mqa_kernel(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        valid_counts: torch.Tensor,
        *,
        layer: AttentionLayer,
        block_size: int,
        is_decode: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """HiSparse attention over physical rows of the hot buffer or staging."""
        fp8_dtype = current_platform.fp8_dtype()
        fp8_attention = self.kv_cache_dtype.startswith("fp8")
        q_buf, indptr_buf, indices_buf = current_workspace_manager().get_simultaneous(
            *self._hisparse_scratch_specs
        )
        if isinstance(q, tuple):
            ql_nope, q_pe = q
            if fp8_attention:
                q = layer._decode_concat_quant_fp8_op(  # type: ignore[attr-defined]
                    ql_nope, q_pe, layer._q_scale
                )
            else:
                q = q_buf[: ql_nope.shape[0]]
                ops.concat_mla_q(ql_nope, q_pe, q)
        elif fp8_attention and q.dtype != fp8_dtype:
            original_q_shape = q.shape
            q, _ = ops.scaled_fp8_quant(q.view(q.shape[0], -1), layer._q_scale)
            q = q.view(original_q_shape)
        # Physical top-k are flat rows: the hot buffer and the staged prefill
        # rows are compact, so their block size need not match block_size.
        if kv_cache.is_contiguous():
            kv_rows = kv_cache.view(-1, kv_cache.shape[-1])
        else:
            kv_rows, _ = flat_kv_row_view(kv_cache, block_size)
        if fp8_attention:
            kv_rows = kv_rows.view(fp8_dtype)

        num_tokens = topk_indices.shape[0]
        indptr = indptr_buf[: num_tokens + 1]
        compact_topk_to_ragged(topk_indices, valid_counts, indptr, indices_buf)
        output = torch.empty(
            [num_tokens, self.num_heads, self.kv_lora_rank],
            dtype=self.q_concat_buffer.dtype,
            device=q.device,
        )
        rocm_aiter_ops.triton_sparse_mla_fwd(
            q,
            kv_rows.view(-1, 1, 1, q.shape[-1]),
            output,
            self.scale,
            indptr,
            indices_buf,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            q_scale=layer._q_scale if fp8_attention else None,
            kv_scale=layer._k_scale if fp8_attention else None,
            attn_sink=None,
            has_invalid=False,
        )
        # Graph padding rows select no keys, and the no-sink normalization of
        # an empty row is NaN.
        output.masked_fill_((valid_counts == 0)[:, None, None], 0)
        return output, None

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, cast

import numpy as np
import torch

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonImpl,
    SparseMLACommonMetadata,
    SparseMLACommonMetadataBuilder,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import np_to_pinned_tensor
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionLayer,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.rocm_aiter_mla import (
    AiterMLAHelper,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    align_blocks_to_rows,
    flat_kv_row_view,
    triton_filter_and_convert_dcp_index,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    triton_convert_req_index_to_global_index as remap_shardq_indices,
)
from vllm.v1.attention.backends.utils import (
    dcp_global_to_local_index,
    get_dcp_local_seq_lens,
)
from vllm.v1.attention.ops import rocm_sp_shardq as sp_shardq
from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
    rocm_sparse_attn_decode_bf16,
    rocm_sparse_attn_prefill,
    rocm_sparse_decode_bf16_num_splits,
)
from vllm.v1.kv_cache_interface import (
    DS_MLA_STATE_CONTENT_BYTES,
    AttentionSpec,
    KVCacheLayout,
)
from vllm.v1.worker.workspace import current_workspace_manager

if TYPE_CHECKING:
    from vllm.model_executor.models.deepseek_v2 import Indexer
logger = init_logger(__name__)


# Cap on the per-step all-gathered prefill KV used by the KV-gather path.
_DCP_PREFILL_KV_GATHER_MAX_BYTES = 4 << 30


@contextlib.contextmanager
def _prefill_sparse_mla_launch():
    """Large-prefill launch config for AITER's Triton sparse MLA.

    AITER's defaults (4 warps, 2 waves/EU) are tuned for decode. For
    thousands of local-head query rows over the KV-gathered prefill rows,
    2 warps at 1 wave/EU measured faster on gfx950. The KV-gather prefill
    launch is eager, so overriding the config for this one call is safe.
    Older AITER builds without these hooks keep their defaults.
    """
    try:
        import aiter.ops.triton.attention.sparse_mla as sm
    except ImportError:
        yield
        return
    get_config = getattr(sm, "_get_config", None)
    async_config = getattr(sm, "_async_launch_config", None)
    if get_config is None or async_config is None:
        yield
        return

    def _config(arch=None):
        cfg = dict(get_config(arch))
        cfg["num_warps"] = 2
        return cfg

    def _async(*args, **kwargs):
        enabled, block_k, _ = async_config(*args, **kwargs)
        return enabled, block_k, 1

    sm._get_config, sm._async_launch_config = _config, _async
    try:
        yield
    finally:
        sm._get_config, sm._async_launch_config = get_config, async_config


@triton.jit
def _kvgather_rows_kernel(
    Pos,
    pos_stride,
    Req,
    Out,
    d0,
    rank_rows,
    lloc,
    il,
    w,
    K: tl.constexpr,
    B: tl.constexpr,
):
    """Global top-k position -> row of the DCP-gathered KV buffer (-1 kept)."""
    t = tl.program_id(0)
    j = tl.program_id(1) * B + tl.arange(0, B)
    m = j < K
    p = tl.load(Pos + t * pos_stride + j, mask=m, other=-1).to(tl.int64)
    r = (tl.load(Req + t) - d0).to(tl.int64)
    owner, lp = dcp_global_to_local_index(p, w, il)
    row = owner * rank_rows + r * lloc + lp
    tl.store(Out + t * K + j, tl.where(p >= 0, row, -1).to(tl.int32), mask=m)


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
        start = tl.load(indptr + row)
        keep = value >= 0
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
    indices: torch.Tensor,
    counts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Preserve each row's valid slot order while removing invalid KV entries.

    Args:
        indices: Per-row KV rows, where ``-1`` marks an invalid entry.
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

    Same selection as aiter ``flydsl_dcp_topk_merge``: the global top-k by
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
    return (
        not kv_cache_dtype.startswith("fp8")
        and head_size == kv_lora_rank
        and (num_prefills > 0 or num_decodes > 0)
    )


def _is_long_bf16_prefill(
    kv_dtype: torch.dtype,
    metadata: "ROCMAiterMLASparseMetadata",
) -> bool:
    return (
        kv_dtype == torch.bfloat16
        and metadata.num_decodes == 0
        and metadata.num_prefills > 0
        and metadata.prefill_max_seq_len > metadata.topk_tokens
    )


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


class ROCMAiterMLASparseBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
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
    def get_metadata_cls() -> type["ROCMAiterMLASparseMetadata"]:
        return ROCMAiterMLASparseMetadata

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


# Indexer writes per shared top-k buffer, in layer construction order.
_INDEX_EPOCHS: dict[int, int] = {}


def _index_epoch(buf: object, owns_indexer: bool) -> int:
    """Number of indexer writes up to and including this layer."""
    # id(): tensors are unhashable, and the buffer outlives every reader.
    epoch = _INDEX_EPOCHS.get(id(buf), 0) + (1 if owns_indexer else 0)
    _INDEX_EPOCHS[id(buf)] = epoch
    return epoch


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


def _dcp_prefill_kvgather_groups(
    md: ROCMAiterMLASparseMetadata, world: int, row_bytes: int, budget: int
) -> list[tuple[int, int, int, int, int]]:
    """Share the actual request grouping between route selection and execution.

    Metadata is per step. Cache the host lengths and grouping across its MLA
    layers, as the execution path did before the selector used this plan.
    """
    groups = getattr(md, "_dcp_kvgather_groups", None)
    if groups is None:
        n_req, d0 = md.num_prefills, md.num_decodes
        il = md.cp_kv_cache_interleave_size
        seq_cpu = cast(torch.Tensor, md.seq_lens)[d0 : d0 + n_req].tolist()
        qsl_cpu = md.query_start_loc[d0 : d0 + n_req + 1].tolist()
        groups, a, mx = [], 0, 0
        for r in range(n_req):
            m2 = max(mx, cdiv(seq_cpu[r], il * world) * il)
            if r > a and world * (r + 1 - a) * m2 * row_bytes > budget:
                groups.append((a, r, mx))
                a, m2 = r, cdiv(seq_cpu[r], il * world) * il
            mx = m2
        groups.append((a, n_req, mx))
        q0 = qsl_cpu[0]
        groups = [(a, b, gl, qsl_cpu[a] - q0, qsl_cpu[b] - q0) for a, b, gl in groups]
        md._dcp_kvgather_groups = groups  # type: ignore[attr-defined]
    return groups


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
        self._use_persistent_metadata = all(
            getattr(attention_context[name].impl, "sinks", None) is None
            and not getattr(attention_context[name].impl, "use_aiter_sparse_mla", False)
            and getattr(attention_context[name].impl, "kv_cache_dtype", None)
            != "fp8_ds_mla"
            for name in layer_names
        )
        # Bounds the KV-split heuristic (see `_sparse_decode_max_split`).
        self._num_compute_units = current_platform.num_compute_units()
        self.max_model_len_tensor = torch.tensor(
            [self.model_config.max_model_len], device=device, dtype=torch.int32
        )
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

    def _sparse_decode_max_split(self, max_seq_len: int) -> int:
        """Cap ``max_split_per_batch`` for the aiter sparse-MLA decode reduce.

        The reduce only covers the selected tokens per row (``<= topk_tokens``),
        so aiter's default (``-1`` => split across every CU) over-fragments it.
        Mirror ``triton_mla.py``: aim for a minimum work per split, round to a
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
            metadata.prefill is not None and metadata.prefill.use_dense_mha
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
        is_long_pure_bf16_prefill = _is_long_bf16_prefill(self._mla_kv_dtype, metadata)
        if (
            self._use_persistent_metadata
            and not dcp
            and not use_triton_sparse
            and not is_long_pure_bf16_prefill
            and num_tokens > 0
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
                torch.cuda.current_stream(self.device).synchronize()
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
        return metadata


# Take from
# https://github.com/deepseek-ai/FlashMLA/blob/main/tests/test_flash_mla_prefill.py#L72
def reference_mla_sparse_prefill(
    q: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor, sm_scale: float, d_v: int
) -> tuple[torch.Tensor, torch.Tensor]:
    import math

    def log2sumexp2(a: torch.Tensor, dim: int) -> torch.Tensor:
        return torch.logsumexp(a * math.log(2), dim=dim) * math.log2(math.e)

    skv = kv.shape[0]
    sq = q.shape[0]
    topk = indices.shape[-1]
    dqk = q.shape[-1]
    indices = indices[:, 0, :]  # [s_q, topk]
    invalid_indices_mask = (indices < 0) | (indices >= skv)
    indices[invalid_indices_mask] = 0
    qs = q  # [s_q, h_q, d_qk]
    kvs = kv[:, 0, :][indices].view(sq, topk, dqk)  # [s_q, topk, d_qk]

    attn_score = (qs @ kvs.transpose(1, 2)).float()  # [s_q, h_q, topk]
    attn_score.masked_fill_(invalid_indices_mask.unsqueeze(1), float("-inf"))
    attn_score *= sm_scale * math.log2(math.e)
    lse = log2sumexp2(attn_score, dim=-1)  # [s_q, h_q]
    attn_score = torch.exp2(attn_score - lse.unsqueeze(-1))  # [s_q, h_q, topk]
    result = attn_score.to(q.dtype) @ kvs[:, :, :d_v]
    return (result, lse)


class ROCMAiterMLASparseImpl(SparseMLACommonImpl[ROCMAiterMLASparseMetadata]):
    supports_dcp = True
    supports_shardq: ClassVar[bool] = True
    supports_dcp_shardq: ClassVar[bool] = True
    can_return_lse_for_decode = True
    use_aiter_sparse_mla = False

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
        self.sinks: torch.Tensor | None = sinks
        self.supports_shardq = (
            envs.VLLM_ROCM_DCP_SHARDQ
            and get_current_vllm_config().parallel_config.decode_context_parallel_size
            == 8
            and kv_cache_dtype == "fp8_e4m3"
            and sinks is None
            and getattr(indexer, "rocm_tiled_fp4", False)
        )
        self.shardq_fp8_q = self.supports_shardq and envs.VLLM_ROCM_DCP_SHARDQ_FP8_Q
        self.kv_per_tensor = kv_cache_dtype == "fp8_e4m3" and (
            envs.VLLM_ROCM_MLA_FP8_KV or envs.VLLM_ROCM_DCP_SHARDQ
        )
        if self.kv_per_tensor:
            self.supports_quant_query_input = True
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
        if self.kv_per_tensor:
            self.supports_quant_query_input = True
        # SP ShardQ hooks for the shared MLA layers. Only this impl has the
        # attribute, so no other backend enters them.
        self.sp_shardq = sp_shardq if envs.VLLM_K3_SP_SHARDQ else None
        if self.dcp_world_size > 1 and (
            (self.kv_cache_dtype != "fp8_ds_mla" and not self.kv_per_tensor)
            or sinks is not None
        ):
            raise NotImplementedError(
                "ROCm sparse DCP requires fp8_ds_mla without sinks"
            )
        if self.kv_cache_dtype == "fp8_ds_mla":
            # The fp8_ds_mla branch of forward_mqa routes to aiter's Triton
            # sparse_mla_fwd, which is validated on gfx950 only.
            from vllm.platforms.rocm import on_gfx950

            if not on_gfx950():
                raise NotImplementedError(
                    "ROCM_AITER_MLA_SPARSE with kv_cache_dtype=fp8_ds_mla "
                    "requires gfx950 (aiter Triton sparse_mla_fwd, "
                    "fp8_dsv32_mla layout)."
                )
        self.supports_dense_mha_prefill = sinks is None  # type: ignore[misc]
        self.masked_mha_available = False

        vllm_config = get_current_vllm_config()
        self.owns_indexer: bool = indexer is not None
        self.dcp_scores = getattr(indexer, "dcp_scores", None)
        self.index_epoch: int = _index_epoch(
            self.topk_indices_buffer, self.owns_indexer
        )
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        q_concat_shape = (max_tokens, num_heads, head_size)
        (self.q_concat_buffer,) = current_workspace_manager().get_simultaneous(
            (q_concat_shape, vllm_config.model_config.dtype),
        )
        self.qk_rope_head_dim: int = mla_args["qk_rope_head_dim"]

        if rocm_aiter_ops.is_triton_sparse_mla_enabled():
            reason = self._aiter_sparse_mla_unsupported_reason(vllm_config)
            if reason is None:
                self.use_aiter_sparse_mla = True
            else:
                logger.warning_once(
                    "VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA is set, but %s; "
                    "using the default sparse MLA path instead.",
                    reason,
                )

    def process_weights_after_loading(self, act_dtype: torch.dtype) -> None:
        super().process_weights_after_loading(act_dtype)
        self._shardq_strided_mla = None
        if self.kv_per_tensor:
            from vllm.models.kimi_k3.amd.ops.flydsl_sparse_mla import (
                flydsl_sparse_mla_fp8ds_fwd,
                flydsl_sparse_mla_fp8ds_supported,
                warmup_per_tensor_mla,
                warmup_shardq_strided_mla,
            )

            heads = self.num_heads * self.dcp_world_size
            warmup_per_tensor_mla(heads, torch.cuda.current_device())
            if self.dcp_world_size > 1 and self.num_heads <= 16:
                warmup_per_tensor_mla(16, torch.cuda.current_device())
            if not warmup_shardq_strided_mla(
                heads,
                get_current_vllm_config().model_config.hf_text_config.index_topk,
                torch.cuda.current_device(),
                q_fp8=True,
                kv_per_tensor=True,
            ):
                raise RuntimeError("576B ShardQ MLA warmup unavailable")
            self._shardq_strided_mla = (
                flydsl_sparse_mla_fp8ds_supported,
                flydsl_sparse_mla_fp8ds_fwd,
            )
        if self.kv_cache_dtype == "fp8_ds_mla":
            # JIT the FlyDSL sparse MLA now, not on the first prefill that
            # reaches it (or never, inside a CUDA-graph capture).
            rocm_aiter_ops.flydsl_sparse_mla_warmup(self.num_heads)
            if self.dcp_world_size > 1:
                # The DCP branch attends every rank's heads (query gather).
                rocm_aiter_ops.flydsl_sparse_mla_warmup(
                    self.num_heads * self.dcp_world_size
                )
            if (
                self.use_shardq
                and rocm_aiter_ops._FLYDSL_SPARSE_MLA
                and rocm_aiter_ops._AITER_ENABLED
            ):
                try:
                    from vllm.models.kimi_k3.amd.ops.flydsl_sparse_mla import (
                        flydsl_sparse_mla_fp8ds_fwd,
                        flydsl_sparse_mla_fp8ds_supported,
                        warmup_shardq_strided_mla,
                    )

                    if warmup_shardq_strided_mla(
                        self.num_heads * self.dcp_world_size,
                        get_current_vllm_config().model_config.hf_text_config.index_topk,
                        torch.cuda.current_device(),
                        q_fp8=self.shardq_fp8_q,
                    ):
                        self._shardq_strided_mla = (
                            flydsl_sparse_mla_fp8ds_supported,
                            flydsl_sparse_mla_fp8ds_fwd,
                        )
                        logger.info_once("ROCm ShardQ MLA: direct padded top-k rows.")
                except Exception as exc:
                    if self.shardq_fp8_q:
                        raise RuntimeError("FP8 ShardQ MLA warmup failed") from exc
                    logger.warning_once(
                        "ROCm ShardQ strided MLA warmup failed (%s); using CSR.", exc
                    )
            if (
                self.use_shardq
                and self.shardq_fp8_q
                and self._shardq_strided_mla is None
            ):
                raise RuntimeError(
                    "FP8 ShardQ Q requires the gfx950 FlyDSL MLA consumer"
                )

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

    def record_logical_topk_ready(self) -> None:
        # This impl shares the top-k indices buffer via SharedTopkIndicesBuffer
        # but does not participate in sparse-MLA index groups.
        pass

    def _forward_mla(
        self,
        layer: AttentionLayer,
        q: torch.Tensor,  # [sq, heads, d_qk]
        kv_c_and_k_pe_cache: torch.Tensor,  # [blocks, heads, d_qk]
        attn_metadata: ROCMAiterMLASparseMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        num_tokens = q.shape[0]
        base_mla_num_heads = AiterMLAHelper.get_actual_mla_num_heads(self.num_heads)
        mla_num_heads = base_mla_num_heads
        need_lse = self.sinks is not None
        from vllm.platforms.rocm import on_gfx942

        # Keep sink attention available for dtypes/head shapes without an
        # AITER return-LSE kernel. Sink layers never need persistent metadata.
        triton_sink_fallback = (
            need_lse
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

        # Long BF16 prefills omit persistent metadata. gfx942's
        # nonpersistent ASM path is unsupported or unsafe for these shapes.
        # Sink attention has its own Triton/LSE dispatch below.
        triton_prefill_fallback = (
            not need_lse
            and on_gfx942()
            and _is_long_bf16_prefill(kv_c_and_k_pe_cache.dtype, attn_metadata)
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
            kv = kv_c_and_k_pe_cache.view(-1, 1, q.shape[-1])
            decode_num_splits = (
                rocm_sparse_decode_bf16_num_splits(
                    num_tokens,
                    q.shape[1],
                    min(attn_metadata.max_seq_len, attn_metadata.topk_tokens),
                )
                if attn_metadata.num_decode_tokens == num_tokens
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
                    ragged_indices=attn_metadata.paged_kv_indices,
                    ragged_indptr=attn_metadata.paged_kv_indptr,
                    num_splits=decode_num_splits,
                )
            else:
                rocm_sparse_attn_prefill(
                    q=q,
                    kv=kv,
                    indices=None,
                    topk_length=None,
                    scale=self.scale,
                    head_dim=q.shape[-1],
                    nope_head_dim=self.kv_lora_rank,
                    rope_head_dim=q.shape[-1] - self.kv_lora_rank,
                    attn_sink=triton_sinks,
                    output=output,
                    ragged_indices=attn_metadata.paged_kv_indices,
                    ragged_indptr=attn_metadata.paged_kv_indptr,
                )
            output = AiterMLAHelper.get_mla_unpadded_o(self.num_heads, output)
            return output, None

        # AITER's nonpersistent return-LSE dispatch has discrete head kernels.
        supported_head_buckets: tuple[int, ...] | None = None
        head_dtype_name = ""
        if need_lse:
            if (
                q.dtype == torch.bfloat16
                and kv_c_and_k_pe_cache.dtype == torch.bfloat16
            ):
                supported_head_buckets = (16, 32, 64, 128)
                head_dtype_name = "BF16"
            elif (
                q.dtype == current_platform.fp8_dtype()
                and kv_c_and_k_pe_cache.dtype == current_platform.fp8_dtype()
            ):
                supported_head_buckets = (16, 128)
                head_dtype_name = "FP8"
            else:
                raise ValueError(
                    "ROCm AITER MLA attention sinks require query and KV to "
                    "both use BF16 or both use FP8, got "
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
                        "ROCm AITER MLA attention sinks support at most 128 "
                        f"padded local {head_dtype_name} heads; increase "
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

        if need_lse:
            # gfx942 has no persistent MLA code object that writes final LSE.
            # The split-KV path consumes the same ragged indices and is exact.
            lse = rocm_aiter_ops.mla_decode_fwd_lse(
                q,
                kv_c_and_k_pe_cache,
                output,
                self.scale,
                attn_metadata.qo_indptr,
                1,
                attn_metadata.paged_kv_indptr,
                attn_metadata.paged_kv_indices,
                attn_metadata.paged_kv_last_page_len,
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

            rocm_aiter_ops.mla_decode_fwd(
                q,
                kv_c_and_k_pe_cache,
                output,
                self.scale,
                attn_metadata.qo_indptr,
                1,
                attn_metadata.paged_kv_indptr,
                attn_metadata.paged_kv_indices,
                attn_metadata.paged_kv_last_page_len,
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

        output = AiterMLAHelper.get_mla_unpadded_o(self.num_heads, output)
        if lse is not None:
            lse = AiterMLAHelper.get_mla_unpadded_o(
                self.num_heads, lse.unsqueeze(-1)
            ).squeeze(-1)

        if self.sinks is not None:
            assert lse is not None
            # Empty ragged rows have only sink mass and no value contribution.
            # AITER can return NaN output/LSE for those rows; do not multiply it
            # by a zero normalization factor and propagate the NaN.
            assert attn_metadata.paged_kv_indptr is not None
            has_keys = (
                attn_metadata.paged_kv_indptr[1:] > attn_metadata.paged_kv_indptr[:-1]
            ).unsqueeze(-1)
            lse = torch.where(has_keys, lse, float("-inf"))
            sink_lse = torch.logaddexp(lse, self.sinks)
            sink_scale = torch.exp(lse - sink_lse)
            output = torch.where(
                has_keys.unsqueeze(-1),
                output.float() * sink_scale.unsqueeze(-1),
                0.0,
            ).to(output.dtype)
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
            [q.shape[0], self.num_heads, self.kv_lora_rank],
            dtype=attn_metadata.attn_out_dtype,
            device=q.device,
        )
        rocm_aiter_ops.triton_sparse_mla_fwd(
            q[:num_actual_tokens],
            kv_c_and_k_pe_cache.view(-1, 1, 1, q.shape[-1]),
            output[:num_actual_tokens],
            self.scale,
            attn_metadata.paged_kv_indptr,
            attn_metadata.paged_kv_indices,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            q_scale=layer._q_scale,
            kv_scale=layer._k_scale,
            attn_sink=self.sinks,
            # triton_convert_req_index_to_global_index writes 0, never -1,
            # for an invalid top-k entry, so no slot in the stream is negative.
            has_invalid=False,
        )
        return output

    def use_dcp_prefill_kvgather(
        self, attn_metadata: ROCMAiterMLASparseMetadata, num_tokens: int
    ) -> bool:
        """Gather the prefill requests' KV instead of every rank's queries when
        that moves fewer bytes (large prefill chunks)."""
        md = attn_metadata
        if getattr(md, "shardq", None) is not None:
            return False
        if self.dcp_world_size <= 1 or md.num_prefills == 0:
            return False
        per_tensor = getattr(self, "kv_per_tensor", False)
        if (
            (self.kv_cache_dtype != "fp8_ds_mla" and not per_tensor)
            or self.sinks is not None
            or (per_tensor and not 1 <= self.num_heads <= 16)
        ):
            return False
        rows = num_tokens - md.num_decode_tokens
        if rows <= 0:
            return False
        w, il = self.dcp_world_size, md.cp_kv_cache_interleave_size
        lloc = cdiv(md.prefill_max_seq_len, il * w) * il
        record_bytes = (
            self.kv_lora_rank + self.qk_rope_head_dim
            if per_tensor
            else DS_MLA_STATE_CONTENT_BYTES["fp8_ds_mla"]
        )
        kv_bytes = w * md.num_prefills * lloc * record_bytes
        # Query all-gather in (FP8 or BF16) + BF16 output all-to-all out.
        query_element_bytes = 1 if per_tensor else 2
        q_bytes = (
            rows
            * self.num_heads
            * w
            * (
                (self.kv_lora_rank + self.qk_rope_head_dim) * query_element_bytes
                + self.kv_lora_rank * 2
            )
        )
        chunk_budget = envs.VLLM_ROCM_DCP_KVGATHER_CHUNK_BYTES
        max_group_bytes = kv_bytes
        if chunk_budget > 0 and md.num_prefills > 1 and kv_bytes > chunk_budget:
            groups = _dcp_prefill_kvgather_groups(md, w, record_bytes, chunk_budget)
            group_bytes = [w * (b - a) * gl * record_bytes for a, b, gl, _, _ in groups]
            kv_bytes = sum(group_bytes)
            max_group_bytes = max(group_bytes)
        # Compare the traffic the implementation will actually move, and bound
        # each allocation rather than the padded whole-batch estimate. Otherwise
        # ragged contexts can select the much larger all-head Q/output fallback
        # even when grouped KV gather moves fewer bytes and uses smaller buffers.
        safe = max_group_bytes <= _DCP_PREFILL_KV_GATHER_MAX_BYTES
        if envs.VLLM_ROCM_DCP_FORCE_KVGATHER:
            logger.info_once(
                "Forcing sparse-MLA DCP prefill KV gather under the 4-GiB "
                "per-group bound (total_kv=%d bytes, max_group=%d bytes, "
                "chunk_budget=%d bytes, query/output=%d bytes).",
                kv_bytes,
                max_group_bytes,
                chunk_budget,
                q_bytes,
            )
            return safe
        return kv_bytes < q_bytes and safe

    def sparse_dcp_prefill_kvgather(
        self,
        q: torch.Tensor,  # [T, H_local, L + P], prefill rows only
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: ROCMAiterMLASparseMetadata,
        row0: int,
        layer: AttentionLayer | None = None,
    ) -> torch.Tensor:
        """Sparse MLA for prefill rows under DCP without query gather or
        output all-to-all: all-gather the prefill requests' packed KV rows
        (one collective), then attend with this rank's heads only."""
        from vllm.distributed import get_dcp_group

        md = attn_metadata
        assert self.topk_indices_buffer is not None
        w, me = self.dcp_world_size, self.dcp_rank
        il, bs = md.cp_kv_cache_interleave_size, md.block_size
        n_req, d0 = md.num_prefills, md.num_decodes
        t = sp_shardq.prefill_rows(q.shape[0])
        dev = q.device
        rows_u8, stride_rows = flat_kv_row_view(kv_c_and_k_pe_cache, bs)
        rows_u8 = rows_u8.view(torch.uint8)
        lloc = cdiv(md.prefill_max_seq_len, il * w) * il

        # VLLM_ROCM_DCP_KVGATHER_CHUNK_BYTES=X: gather the KV of a few requests
        # at a time, so the gathered buffer stays near X instead of
        # w * n_req * (longest request) bytes (every request is padded to the
        # longest). Requests are grouped the same way on every rank.
        budget = envs.VLLM_ROCM_DCP_KVGATHER_CHUNK_BYTES
        row_bytes = rows_u8.shape[1]
        # SP ShardQ attends all of its rows from one gathered buffer.
        if (
            budget > 0
            and n_req > 1
            and not sp_shardq.taking()
            and w * n_req * lloc * row_bytes > budget
        ):
            groups = _dcp_prefill_kvgather_groups(md, w, row_bytes, budget)
            out = torch.empty(
                (t, q.shape[1], self.kv_lora_rank),
                dtype=md.attn_out_dtype,
                device=dev,
            )
            for a, b, gl, ra, rb in groups:
                self._kvgather_attend(
                    q[ra:rb],
                    out[ra:rb],
                    rows_u8,
                    stride_rows,
                    md,
                    row0 + ra,
                    d0 + a,
                    b - a,
                    gl,
                    layer,
                )
            return out

        # This rank's local rows of each prefill request at a fixed stride lloc.
        # They depend only on the step's metadata, which every sparse MLA
        # layer of the group shares: build them once per metadata object.
        slots = getattr(md, "_dcp_kvgather_slots", None)
        if slots is None:
            seq = cast(torch.Tensor, md.seq_lens)[d0 : d0 + n_req]
            local_len = get_dcp_local_seq_lens(seq, w, me, il)
            lp = torch.arange(lloc, device=dev, dtype=torch.int64)
            bt = md.block_table[d0 : d0 + n_req]
            blk = torch.gather(
                bt, 1, (lp // bs).clamp(max=bt.shape[1] - 1).expand(n_req, -1)
            ).to(torch.int64)
            slots = blk * stride_rows + lp % bs
            slots = torch.where(lp[None, :] < local_len[:, None], slots, 0).flatten()
            md._dcp_kvgather_slots = slots  # type: ignore[attr-defined]
        local = rows_u8.index_select(0, slots)
        gathered = get_dcp_group().all_gather(local, dim=0)  # [w*n_req*lloc, B]

        # Global top-k positions -> rows of the gathered buffer.
        pos = self.topk_indices_buffer[row0 : row0 + t, : md.topk_tokens]
        idx = torch.empty((t, md.topk_tokens), dtype=torch.int32, device=dev)
        if t:
            _kvgather_rows_kernel[(t, triton.cdiv(md.topk_tokens, 512))](
                pos,
                pos.stride(0),
                md.req_id_per_token[row0:],
                idx,
                d0,
                n_req * lloc,
                lloc,
                il,
                w,
                md.topk_tokens,
                512,
            )
        if sp_shardq.attend(self, gathered, idx, md, layer):
            # SP ShardQ attended its own rows and wrote their o_proj output.
            return q.new_empty((0, q.shape[1], self.kv_lora_rank))
        out = torch.empty(
            (t, q.shape[1], self.kv_lora_rank), dtype=md.attn_out_dtype, device=dev
        )
        self._kvgather_consume(q, gathered, idx, out, layer)
        return out

    def _kvgather_attend(
        self,
        q: torch.Tensor,
        out: torch.Tensor,
        rows_u8: torch.Tensor,
        stride_rows: int,
        md: ROCMAiterMLASparseMetadata,
        row0: int,
        req0: int,
        n_req: int,
        lloc: int,
        layer: AttentionLayer | None = None,
    ) -> None:
        """sparse_dcp_prefill_kvgather for requests [req0, req0 + n_req) only,
        whose query rows are q (batch rows row0...), padded to lloc."""
        from vllm.distributed import get_dcp_group

        assert self.topk_indices_buffer is not None
        w, me = self.dcp_world_size, self.dcp_rank
        il, bs = md.cp_kv_cache_interleave_size, md.block_size
        t, dev = q.shape[0], q.device
        cache = getattr(md, "_dcp_kvgather_gslots", None)
        if cache is None:
            cache = {}
            md._dcp_kvgather_gslots = cache  # type: ignore[attr-defined]
        slots = cache.get(req0)
        if slots is None:
            seq = cast(torch.Tensor, md.seq_lens)[req0 : req0 + n_req]
            local_len = get_dcp_local_seq_lens(seq, w, me, il)
            lp = torch.arange(lloc, device=dev, dtype=torch.int64)
            bt = md.block_table[req0 : req0 + n_req]
            blk = torch.gather(
                bt, 1, (lp // bs).clamp(max=bt.shape[1] - 1).expand(n_req, -1)
            ).to(torch.int64)
            slots = blk * stride_rows + lp % bs
            slots = torch.where(lp[None, :] < local_len[:, None], slots, 0).flatten()
            cache[req0] = slots
        local = rows_u8.index_select(0, slots)
        gathered = get_dcp_group().all_gather(local, dim=0)  # [w*n_req*lloc, B]
        del local
        if not t:
            return
        pos = self.topk_indices_buffer[row0 : row0 + t, : md.topk_tokens]
        idx = torch.empty((t, md.topk_tokens), dtype=torch.int32, device=dev)
        _kvgather_rows_kernel[(t, triton.cdiv(md.topk_tokens, 512))](
            pos,
            pos.stride(0),
            md.req_id_per_token[row0:],
            idx,
            req0,
            n_req * lloc,
            lloc,
            il,
            w,
            md.topk_tokens,
            512,
        )
        self._kvgather_consume(q, gathered, idx, out, layer)

    def _kvgather_consume(
        self,
        q: torch.Tensor,
        gathered: torch.Tensor,
        indices: torch.Tensor,
        out: torch.Tensor,
        layer: AttentionLayer | None,
    ) -> None:
        """Attend with local heads, retaining the cache's numerical contract."""
        if self.kv_per_tensor:
            from vllm.models.kimi_k3.amd.ops.flydsl_sparse_mla import (
                flydsl_sparse_mla_fp8ds_fwd,
            )

            if layer is None or q.dtype != torch.float8_e4m3fn:
                raise ValueError("576B KV gather requires FP8 Q and layer descales")
            if not 1 <= q.shape[1] <= 16:
                raise ValueError("576B KV gather supports at most 16 local heads")
            indptr, packed = _compact_dcp_indices(indices)
            # The native FP8 MFMA tile is 16 heads; padding does not replicate
            # queries across ranks and is much smaller than the 96-head path.
            padded_q = torch.zeros(
                (q.shape[0], 16, q.shape[2]), dtype=q.dtype, device=q.device
            )
            padded_q[:, : q.shape[1]].copy_(q)
            padded_out, _ = flydsl_sparse_mla_fp8ds_fwd(
                padded_q,
                gathered,
                indptr,
                packed,
                self.scale * layer._q_scale_float * layer._k_scale_float,
                kv_per_tensor=True,
                output_scale=layer._k_scale_float,
            )
            out.copy_(padded_out[:, : q.shape[1]])
            return
        indptr = (
            torch.arange(q.shape[0] + 1, dtype=torch.int32, device=q.device)
            * indices.shape[1]
        )
        with _prefill_sparse_mla_launch():
            rocm_aiter_ops.triton_sparse_mla_fwd(
                q,
                gathered.unsqueeze(1),
                out,
                self.scale,
                indptr,
                indices.flatten(),
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                has_invalid=True,
            )

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: ROCMAiterMLASparseMetadata,
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # NOTE(lucas): for the sparse FlashMLA kernels the kernels want to use
        # MQA 576/512 approach for both prefill and decode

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

        kv_c_and_k_pe_cache, block_stride_rows = flat_kv_row_view(
            kv_c_and_k_pe_cache, attn_metadata.block_size
        )

        if self.dcp_world_size > 1:
            if (
                not fp8_ds_mla_cache and not self.kv_per_tensor
            ) or self.sinks is not None:
                raise NotImplementedError(
                    "ROCm sparse DCP requires fp8_ds_mla without sinks"
                )
            assert self.topk_indices_buffer is not None
            score_only = self.dcp_scores is not None and not attn_metadata.num_prefills
            # VLLM_ROCM_DSA_MULTISTREAM: the aux stream already gathered and
            # merged the scores; wait for it and take its CSR slots.
            ms_state = getattr(self, "_dsa_ms_state", None)
            ms_merged = (
                ms_state.take_pending(num_actual_toks)
                if ms_state is not None and score_only
                else None
            )
            if ms_merged is not None:
                packed, indptr = ms_merged
                compact = True
            elif score_only:
                from vllm.distributed import get_dcp_group

                assert self.dcp_scores is not None

                token_pages = getattr(attn_metadata, "_dcp_token_pages", None)
                if token_pages is None or token_pages.shape[0] != num_actual_toks:
                    token_pages = attn_metadata.block_table[
                        attn_metadata.req_id_per_token[:num_actual_toks]
                    ]
                    attn_metadata._dcp_token_pages = token_pages
                local_scores = self.dcp_scores[:num_actual_toks]
                local_idx = self.topk_indices_buffer[:num_actual_toks]
                # Kimi-K3.1 amd_kernels (set by its DSA layer): one launch for the
                # score gather + merge
                akr_dsa = getattr(self, "_akr_dsa", None)
                merged = (
                    akr_dsa.gather_merge(
                        local_scores,
                        local_idx,
                        token_pages,
                        attn_metadata.block_size,
                        block_stride_rows,
                    )
                    if akr_dsa is not None
                    else None
                )
                if merged is not None:
                    packed, indptr = merged
                else:
                    scores = (
                        get_dcp_group()
                        .all_gather(local_scores.view(torch.int32), dim=1)
                        .view(torch.float32)
                    )
                    packed, indptr = merge_dcp_scores(
                        scores,
                        local_idx,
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
                # Pack every step, prefill included: the gathered-heads kernel then
                # walks this rank's ~topk / dcp_world_size keys per row instead of
                # all topk (same keys in the same order, so the output is unchanged).
                indptr, packed = _compact_dcp_indices(indices)
                compact = True
            akr_dsa = getattr(self, "_akr_dsa", None)
            if (
                akr_dsa is not None
                and not attn_metadata.num_prefills
                and not self.kv_per_tensor
            ):
                # Kimi-K3.1 amd_kernels: the DCP decode kernel (bf16 out, natural-log
                # lse)
                akr_out = akr_dsa.sparse_mla_decode(
                    q,
                    kv_c_and_k_pe_cache,
                    indptr,
                    packed,
                    self.scale,
                    attn_metadata.attn_out_dtype,
                )
                if akr_out is not None:
                    return akr_out
            output = torch.empty(
                (q.shape[0], q.shape[1], self.kv_lora_rank),
                dtype=attn_metadata.attn_out_dtype,
                device=q.device,
            )
            if self.kv_per_tensor:
                from vllm.models.kimi_k3.amd.ops.flydsl_sparse_mla import (
                    flydsl_sparse_mla_fp8ds_fwd,
                )

                if q.dtype != torch.float8_e4m3fn:
                    raise RuntimeError("576B DCP requires quantized E4M3 Q")
                return flydsl_sparse_mla_fp8ds_fwd(
                    q,
                    kv_c_and_k_pe_cache,
                    indptr,
                    packed,
                    self.scale * layer._q_scale_float * layer._k_scale_float,
                    out=output,
                    return_lse=True,
                    kv_per_tensor=True,
                    output_scale=layer._k_scale_float,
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
            topk_indices = fit_kpool_indices_to_aiter(
                self.topk_indices_buffer[:num_actual_toks], attn_metadata.topk_tokens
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
            assert self.sinks is None, (
                "the fp8_ds_mla sparse MLA path does not support attention sinks"
            )
            if q.dtype != torch.bfloat16:
                # A packed fp8 query would need a q_scale the aiter wrapper
                # does not accept; only the dequantized bf16 form is supported.
                raise NotImplementedError(
                    f"fp8_ds_mla sparse MLA requires a bf16 query, got {q.dtype}"
                )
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
                # index stream already uses. The DCP branch above does the
                # same.
                kv_c_and_k_pe_cache.view(torch.uint8).unsqueeze(1),
                output,
                self.scale,
                attn_metadata.paged_kv_indptr,
                attn_metadata.paged_kv_indices,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                # triton_convert_req_index_to_global_index writes 0, never -1,
                # for an invalid top-k entry, so no slot in the stream is
                # negative.
                has_invalid=False,
            )
            return output, None

        # write the latent and rope to kv cache
        if fp8_attention:
            kv_c_and_k_pe_cache = kv_c_and_k_pe_cache.view(current_platform.fp8_dtype())
            if q.dtype != current_platform.fp8_dtype():
                original_q_shape = q.shape
                q, _ = ops.scaled_fp8_quant(q.view(q.shape[0], -1), layer._q_scale)
                q = q.view(original_q_shape)
        if self.use_aiter_sparse_mla:
            output = self._forward_mla_aiter(
                layer, q, kv_c_and_k_pe_cache, attn_metadata
            )
            return output, None
        mla_padded_q = AiterMLAHelper.get_mla_padded_q(self.num_heads, q)
        return self._forward_mla(
            layer, mla_padded_q, kv_c_and_k_pe_cache.unsqueeze(1), attn_metadata
        )

    def forward_mqa_shardq(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: ROCMAiterMLASparseMetadata,
        layer: AttentionLayer,
    ) -> torch.Tensor:
        """ROCm DCP ShardQ over the gathered dense context.

        Query and output use ShardQ's peer row push into the same IPC heap
        as the FlyDSL context gather, in successive lifetimes. AITER's
        sparse-MLA kernel then runs this rank's token slice with every head, so
        no DCP LSE reduction or output combine remains.
        """
        from vllm.v1.attention.ops.shardq import shard_q, unshard_out

        shardq = attn_metadata.shardq
        assert shardq is not None and self.topk_indices_buffer is not None
        context = shardq.gathered_context
        if context is None:
            raise NotImplementedError("ROCm ShardQ is currently enabled only under DCP")
        if not self.kv_per_tensor or self.sinks is not None:
            raise NotImplementedError(
                "ROCm DCP ShardQ requires 576B per-tensor FP8 KV without sinks"
            )
        num_decode_tokens = shardq.num_decode_tokens
        # Quantize only ShardQ prefill rows. The caller retains the original
        # BF16 Q for mixed-step decode, whose existing DCP path is unchanged.
        if isinstance(q, tuple):
            q = torch.cat([part[num_decode_tokens:] for part in q], dim=-1)
        else:
            q = q[num_decode_tokens:]
        scale = self.scale * layer._q_scale_float * layer._k_scale_float
        if q.dtype == torch.bfloat16:
            # Same static per-tensor convention as B300 prims_ts. Scale stays
            # on the host for the consumer and on device for quantization;
            # neither is sampled from runtime Q during graph capture.
            shape = q.shape
            q, _ = ops.scaled_fp8_quant(q.reshape(shape[0], -1), layer._q_scale)
            q = q.view(shape)
            if q.dtype != torch.float8_e4m3fn:
                raise NotImplementedError("ShardQ FP8 Q requires E4M3FN")
        elif q.dtype != torch.float8_e4m3fn:
            raise NotImplementedError(f"ShardQ requires E4M3 Q, got {q.dtype}")
        query_buffer, output_buffer = context.peer_exchange_buffers(q.device)
        logger.info_once(
            "ROCm ShardQ is pushing Q and output rows through the context IPC heap."
        )
        q = shard_q(q, shardq.split, use_sm=True, peer_buffer=query_buffer)
        num_heads = q.shape[1]
        cache = context.mla_view(kv_c_and_k_pe_cache)
        cache, block_stride_rows = flat_kv_row_view(cache, context.block_size)

        logical_topk = fit_kpool_indices_to_aiter(
            self.topk_indices_buffer[
                num_decode_tokens : num_decode_tokens + q.shape[0]
            ],
            attn_metadata.topk_tokens,
        )
        physical_topk, valid_counts = remap_shardq_indices(
            shardq.req_id_per_token,
            context.block_table,
            logical_topk,
            BLOCK_SIZE=context.block_size,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            NUM_TOPK_TOKENS=attn_metadata.topk_tokens,
            return_valid_counts=True,
        )
        output = torch.empty(
            (q.shape[0], num_heads, self.kv_lora_rank),
            dtype=attn_metadata.attn_out_dtype,
            device=q.device,
        )
        cache = cache.view(torch.uint8).unsqueeze(1)
        strided = getattr(self, "_shardq_strided_mla", None)
        flat_indices = physical_topk.view(-1)
        row_stride = physical_topk.shape[1]
        if strided is not None and strided[0](
            q,
            cache,
            valid_counts,
            flat_indices,
            out=output,
            kv_row_stride=row_stride,
            kv_per_tensor=True,
        ):
            strided[1](
                q,
                cache,
                valid_counts,
                flat_indices,
                scale,
                out=output,
                kv_row_stride=row_stride,
                kv_per_tensor=True,
                output_scale=layer._k_scale_float,
            )
        else:
            if self.shardq_fp8_q:
                raise RuntimeError("FP8 ShardQ Q cannot fall back to a BF16 MLA kernel")
            indptr, packed = _compact_dcp_indices(physical_topk, valid_counts)
            with _prefill_sparse_mla_launch():
                rocm_aiter_ops.triton_sparse_mla_fwd(
                    q,
                    cache,
                    output,
                    self.scale,
                    indptr,
                    packed,
                    kv_lora_rank=self.kv_lora_rank,
                    qk_rope_head_dim=self.qk_rope_head_dim,
                    has_invalid=False,
                )
        return unshard_out(
            output,
            shardq.split,
            use_sm=True,
            peer_buffer=output_buffer,
            num_leading_rows=num_decode_tokens,
        )
